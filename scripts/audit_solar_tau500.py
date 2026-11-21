#!/usr/bin/env python3
"""Locate each verified column's continuum optical-depth-one surface at 500 nm."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from nd_metrics import assemble, sha


OBSERVABLE = "continuum_total_extinction_500_nm"
TABLE_FORMAT = "map_phase4_500nm_logbicubic_v1"
EMBEDDED_FORMAT = "map_phase4_absorption_logbicubic_v1"
ROLES = ("absorption","extinction")
DOMAIN_FORMAT = "map.tau500.qualification.v1"
OK, OUTSIDE, MASKED, UNVERIFIED, INVALID, NO_CROSSING = range(6)
STATUS = {
    OK: "available",
    OUTSIDE: "outside_table",
    MASKED: "opacity_table_masked",
    UNVERIFIED: "unverified_domain",
    INVALID: "invalid_material_or_extinction",
    NO_CROSSING: "no_crossing_in_verified_column",
}


def require_sha(path, expected):
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("expected a lowercase SHA256 identity")
    if sha(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


class Opacity500:
    def __init__(self, table_path, table_sha, domain_path, domain_sha, eos_sha,
                 allow_numerical_smoke=False):
        require_sha(table_path, table_sha)
        require_sha(domain_path, domain_sha)
        domain = json.loads(domain_path.read_text())
        with h5py.File(table_path) as table:
            meta = json.loads(bytes(table["metadata"][:]))
            self.x, self.y = table["logrho"][:], table["logT"][:]
            self.jets = {role:table[f"kappa500_{role}_log_jets"][:] for role in ROLES}
            common_mask = table["valid_cell"][:]
            masks = {role:table[f"kappa500_{role}_valid_cell"][:] if meta["format"]==TABLE_FORMAT
                     else common_mask for role in ROLES}
        if (meta["format"] not in (TABLE_FORMAT,EMBEDDED_FORMAT) or meta["coordinates"] != "natural_log_rho_T" or
                meta["units"] != "cm^2 g^-1" or meta["jet_order"] != ["F","Fx","Fy","Fxy"] or
                meta["identity"]["eos_table_sha256"] != eos_sha):
            raise ValueError("500 nm extinction schema, units or EOS identity mismatch")
        if meta["format"] == TABLE_FORMAT and (
                meta.get("wavelength_nm") != 500. or meta.get("role_masks") !=
                {role:f"kappa500_{role}_valid_cell" for role in ROLES}):
            raise ValueError("standalone opacity requires explicitly identified 500 nm roles")
        nx, ny = len(self.x), len(self.y)
        if (min(nx,ny) < 2 or meta.get("shape") != [nx,ny] or
                any(a.ndim != 1 or not np.isfinite(a).all() or np.any(np.diff(a) <= 0.)
                    for a in (self.x,self.y)) or
                any(jets.shape != (nx,ny,4) or not np.isfinite(jets).all()
                    for jets in self.jets.values()) or
                any(mask.shape != (nx-1,ny-1) or not np.isin(mask,[0,1]).all()
                    for mask in (common_mask,*masks.values()))):
            raise ValueError("invalid 500 nm extinction axes, jets or cell mask")
        if (domain.get("format") != DOMAIN_FORMAT or domain.get("observable") != OBSERVABLE or
                domain.get("table_sha256") != table_sha or domain.get("eos_table_sha256") != eos_sha):
            raise ValueError("500 nm domain record identity mismatch")
        self.domain_status = domain.get("status")
        if self.domain_status == "qualified":
            if meta["format"] != TABLE_FORMAT:
                raise ValueError("physical domain requires a standalone 500 nm opacity table")
            evidence = domain.get("evidence")
            if not isinstance(evidence,list) or not evidence:
                raise ValueError("qualified 500 nm domain requires pinned evidence")
            for item in evidence:
                require_sha(domain_path.parent/item["path"],item["sha256"])
        elif self.domain_status != "numerical_smoke_only" or not allow_numerical_smoke:
            raise ValueError("domain is unqualified; numerical replay requires explicit smoke mode")
        self.table_mask, self.verified = {}, {}
        for role in ROLES:
            cells = np.asarray(domain["verified_cells"][role])
            if cells.shape != common_mask.shape or not np.isin(cells,[0,1]).all():
                raise ValueError("invalid independent 500 nm validation mask")
            self.table_mask[role] = (common_mask != 0) & (masks[role] != 0)
            self.verified[role] = (cells != 0) & self.table_mask[role]
        self.limits = {}
        for name, bound in domain.get("limits",{}).items():
            if (name not in ("rho_g_cm3","temperature_K") or len(bound) != 2 or
                    not np.isfinite(bound).all() or not 0. < bound[0] <= bound[1]):
                raise ValueError("invalid 500 nm verification envelope")
            self.limits[name] = bound
        self.identity = {
            "observable": OBSERVABLE, "table_sha256": table_sha,
            "table_format": meta["format"], "table_physical_identity": meta["identity"],
            "eos_table_sha256": eos_sha, "domain_sha256": domain_sha,
            "domain_status": self.domain_status,
            "verified_table_cells_by_role": {role:int(self.verified[role].sum()) for role in ROLES},
            "native_table_cells": int(common_mask.size),
            "table_density_range_g_cm3":np.exp(self.x[[0,-1]]).tolist(),
            "table_temperature_range_K":np.exp(self.y[[0,-1]]).tolist(),
            "limits": self.limits,
        }

    def lookup(self, rho, temperature, role):
        """Return chi in cm^-1 and independent admission codes for 1D batches."""
        table_mask, verified, jets = self.table_mask[role], self.verified[role], self.jets[role]
        valid_material = (np.isfinite(rho) & np.isfinite(temperature) &
                          (rho > 0.) & (temperature > 0.))
        x = np.log(rho,where=valid_material,out=np.full(rho.shape,np.nan))
        y = np.log(temperature,where=valid_material,out=np.full(rho.shape,np.nan))
        inside = (valid_material & (self.x[0] <= x) & (x <= self.x[-1]) &
                  (self.y[0] <= y) & (y <= self.y[-1]))
        status = np.full(x.shape,INVALID,dtype=np.uint8)
        status[valid_material] = OUTSIDE
        status[inside] = MASKED
        i = np.clip(np.searchsorted(self.x,x,side="right")-1,0,len(self.x)-2)
        j = np.clip(np.searchsorted(self.y,y,side="right")-1,0,len(self.y)-2)
        ci, cj = np.full(x.shape,-1), np.full(x.shape,-1)
        # At exact coordinates use an incident validated cell, without snapping.
        for di,dj in ((0,0),(0,1),(1,0),(1,1)):
            possible = inside & (i >= di) & (j >= dj)
            if di:
                possible &= x == self.x[i]
            if dj:
                possible &= y == self.y[j]
            ii, jj = np.maximum(i-di,0), np.maximum(j-dj,0)
            status[possible & table_mask[ii,jj]] = UNVERIFIED
            use = possible & verified[ii,jj] & (ci < 0)
            ci[use], cj[use] = ii[use], jj[use]
        admitted = ci >= 0
        for name,values in (("rho_g_cm3",rho),("temperature_K",temperature)):
            if name in self.limits:
                low,high = self.limits[name]
                admitted &= (low <= values) & (values <= high)
        i,j = ci[admitted], cj[admitted]
        hx,hy = self.x[i+1]-self.x[i], self.y[j+1]-self.y[j]
        u,v = (x[admitted]-self.x[i])/hx,(y[admitted]-self.y[j])/hy
        sx,sy = u*u*(3.-2.*u), v*v*(3.-2.*v)
        bx,by = (1.-sx,sx),(1.-sy,sy)
        dx,dy = (u*(1.-u)**2,-u*u*(1.-u)),(v*(1.-v)**2,-v*v*(1.-v))
        ref = jets[i,j,0]
        log_kappa = ref.copy()
        for a in (0,1):
            for b in (0,1):
                value,rx,rt,mixed = jets[i+a,j+b].T
                log_kappa += (bx[a]*by[b]*(value-ref) + dx[a]*by[b]*hx*rx +
                              bx[a]*dy[b]*hy*rt + dx[a]*dy[b]*hx*hy*mixed)
        chi = np.full(x.shape,np.nan)
        with np.errstate(over="ignore",under="ignore",invalid="ignore"):
            chi[admitted] = rho[admitted] * np.exp(log_kappa)
        status[admitted] = np.where(np.isfinite(chi[admitted]) & (chi[admitted]>0.),OK,INVALID)
        return chi,status


def assess_columns(rho, temperature, z_faces, opacity, role, include_opacity=False):
    """Measure surface paths and full native-state coverage independently."""
    if rho.shape != temperature.shape or rho.ndim != 2 or len(z_faces) != rho.shape[0]+1:
        raise ValueError("expected [vertical cell,horizontal column] fields")
    if not np.isfinite(z_faces).all() or np.any(np.diff(z_faces)<=0):
        raise ValueError("vertical faces must increase upward")
    nz,nc = rho.shape
    height, tau = np.full(nc,np.nan), np.zeros(nc)
    crossed = np.full(nc,-1,dtype=int)
    first_bad = np.full(nc,-1,dtype=int)
    status = np.full(nc,NO_CROSSING,dtype=np.uint8)
    native_codes = np.empty((nz,nc),dtype=np.uint8)
    native_chi = np.empty((nz,nc)) if include_opacity else None
    for k in range(nz-1,-1,-1):
        chi,codes = opacity.lookup(rho[k],temperature[k],role)
        native_codes[k] = codes
        if include_opacity:
            native_chi[k] = np.where(codes==OK,chi,np.nan)
        bad = (first_bad < 0) & (codes != OK)
        first_bad[bad] = k
        failed_before_crossing = bad & (crossed < 0)
        status[failed_before_crossing] = codes[failed_before_crossing]
        active = np.flatnonzero(first_bad < 0)
        dz = z_faces[k+1]-z_faces[k]
        bottom_tau = tau[active]+chi[active]*dz
        hit = (bottom_tau >= 1.) & (crossed[active] < 0)
        hits = active[hit]
        height[hits] = z_faces[k+1] - (1.-tau[hits])/chi[hits]
        crossed[hits],status[hits] = k,OK
        tau[active] = bottom_tau
    fully_covered = first_bad < 0
    surfaces = {
        "z_tau1_cm":height, "surface_status":status, "crossing_cell_z_index":crossed,
        "first_unverified_cell_z_index":first_bad, "full_column_verified":fully_covered,
        "tau_at_last_contiguous_verified_lower_face":tau,
        "tau_at_physical_bottom":np.where(fully_covered,tau,np.nan),
    }
    native = {"native_status":native_codes}
    if include_opacity:
        native["native_chi_cm_inverse"] = native_chi
    return surfaces,native


def audit(manifest, table, table_sha, domain, domain_sha, allow_smoke=False, include_opacity=False):
    data = assemble(manifest)
    m, u = data["metadata"], data["U"]
    c = m["config"]
    if c.get("eos") != "solar_free_energy_table" or c.get("problem") != "solar_column":
        raise ValueError("500 nm audit requires a committed solar EOS column snapshot")
    d,v = c["ndim"],c["ncomp"]
    z = c["solar_column"]["vertical_axis"]
    if z!=d-1 or c["boundary"][z]=="periodic":
        raise ValueError("500 nm integration requires a bounded vertical axis")
    model = Opacity500(table,table_sha,domain,domain_sha,c["eos_table_sha256"],allow_smoke)
    # Conservative HDF5 fields are in [z,y,x] order, including inactive axes.
    nz = c["global_shape"][z]
    horizontal_shape = tuple(c["global_shape"][:z][::-1])
    def columns(values):
        return np.moveaxis(values,2-z,0).reshape(nz,-1)
    density = columns(u[0])*c["unit_density"]
    temperature = columns(data["temperature_K"])
    units = c["unit_length"]
    low,high = np.array(c["bounds"][2*z:2*z+2])*units
    z_faces = np.linspace(low,high,nz+1)
    fields,coverage,surfaces = {},{},{}
    if include_opacity:
        fields["native_temperature_K"] = temperature.reshape((nz,*horizontal_shape))
        fields["native_density_g_cm3"] = density.reshape((nz,*horizontal_shape))
    for role in ROLES:
        surface,native = assess_columns(density,temperature,z_faces,model,role,include_opacity)
        surfaces[role] = surface
        fields.update({f"{role}_{key}":value.reshape(horizontal_shape) for key,value in surface.items()})
        fields.update({f"{role}_{key}":value.reshape((nz,*horizontal_shape)) for key,value in native.items()})
        codes = native["native_status"]
        coverage[role] = {
            "native_cell_status_counts":{name:int(np.sum(codes==code)) for code,name in STATUS.items()
                                         if code!=NO_CROSSING},
            "available_native_cells_by_layer":np.sum(codes==OK,axis=1).tolist(),
            "full_columns_verified":int(surface["full_column_verified"].sum()),
            "surface_status_counts":{name:int(np.sum(surface["surface_status"]==code))
                                     for code,name in STATUS.items()},
        }
    # The primary tau500=1 state is the total-extinction crossing.
    result = surfaces["extinction"]
    hit = result["surface_status"]==OK
    layer = result["crossing_cell_z_index"][hit]

    def sampled(values):
        surface = np.full(len(hit),np.nan)
        surface[hit] = values[layer,np.flatnonzero(hit)]
        return surface

    result["T_tau1_K"] = sampled(temperature)
    result["rho_tau1_g_cm3"] = sampled(density)
    speed = c["unit_velocity"]
    for component in range(v):
        result[f"v{'xyz'[component]}_tau1_cm_s"] = sampled(columns(u[1+component]/u[0])*speed)
    if c["physics"] == "ideal_mhd":
        b_unit = np.sqrt(4*np.pi*c["unit_density"])*speed
        for component in range(v):
            result[f"B{'xyz'[component]}_tau1_gauss"] = sampled(columns(data["B"][component])*b_unit)
    for key in ("T_tau1_K","rho_tau1_g_cm3",*(f"v{axis}_tau1_cm_s" for axis in "xyz"[:v])):
        fields[key] = result[key].reshape(horizontal_shape)
    if c["physics"] == "ideal_mhd":
        for axis in "xyz"[:v]:
            key = f"B{axis}_tau1_gauss"
            fields[key] = result[key].reshape(horizontal_shape)
    fields[f"{'xyz'[z]}_faces_cm"] = z_faces
    for axis in range(z):
        n = c["global_shape"][axis]
        x1,x2 = c["bounds"][2*axis:2*axis+2]
        fields[f"{'xyz'[axis]}_center_cm"] = (x1+(np.arange(n)+.5)*(x2-x1)/n)*units
    total_columns = len(hit)
    all_native = all(coverage[role]["full_columns_verified"]==total_columns for role in ROLES)
    report = {
        "format":"map.tau500.surface_audit.v1", "identity":model.identity,
        "snapshot_manifest":str(manifest), "snapshot_manifest_sha256":sha(manifest),
        "snapshot_shard_count":len(m["shards"]),
        "accepted_step":m["clock"]["nstep"], "time_seconds":m["clock"]["time"]*units/speed,
        "horizontal_axis_order":list("xyz"[:z][::-1]), "horizontal_shape":horizontal_shape,
        "vertical_axis":"xyz"[z], "physical_top_cm":float(high), "status_codes":STATUS,
        "coverage":coverage, "total_native_cells":int(density.size), "total_columns":total_columns,
        "all_native_cells_in_supplied_domain_both_roles":all_native,
        "full_native_column_qualified":all_native and model.domain_status=="qualified",
        "native_temperature_range_K":[float(temperature.min()),float(temperature.max())],
        "native_density_range_g_cm3":[float(density.min()),float(density.max())],
        "extinction_surface_available_fraction":int(hit.sum())/total_columns,
        "quadrature":"cell-center extinction held constant within each finite volume",
        "sampled_fields":"crossing-cell state with CT face-to-center magnetic reconstruction",
    }
    return report,fields


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--table",type=Path,required=True)
    p.add_argument("--table-sha256",required=True)
    p.add_argument("--domain",type=Path,required=True)
    p.add_argument("--domain-sha256",required=True)
    p.add_argument("--allow-numerical-smoke",action="store_true")
    p.add_argument("--include-opacity-fields",action="store_true",
                   help="save monochromatic coefficients and material states on all native cells")
    p.add_argument("--require-full-qualification",action="store_true",
                   help="return status 3 if the full snapshot is outside the qualified domain")
    p.add_argument("--output",type=Path,required=True,help="audit JSON with a sibling compressed NPZ")
    a=p.parse_args()
    report,fields = audit(a.manifest,a.table,a.table_sha256,a.domain,a.domain_sha256,
                          a.allow_numerical_smoke,a.include_opacity_fields)
    arrays = a.output.with_suffix(".npz")
    if a.output.suffix != ".json" or a.output.exists() or arrays.exists():
        p.error("choose a fresh .json report location")
    with arrays.open("xb") as stream:
        np.savez_compressed(stream,**fields)
    report["columns"] = {"file":arrays.name,"sha256":sha(arrays)}
    with a.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    if a.require_full_qualification and not report["full_native_column_qualified"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
