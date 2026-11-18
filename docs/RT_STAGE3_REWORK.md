# Retained Stage3 failures and rework

## 2026-11-18: translated D3 affine fixture normalization

Parent snapshot74942e5 D3V3 Debug rt_face_test failed its newly added translated
geometry affine interpolation sanity check. Executor reproduced in own D3
Debug and retained raw build/rt-stage3-smoke/d3-affine-failure.log:

    value=-47.276098290089514 exact=-47.276098290089536
    error=2.1316282072803006e-14 anchor=728 normal=2 angle=8 translated=1

The original fixture used a fixed 2e-14 absolute tolerance even after adding a
translated affine field of magnitude47.3. Error is4.51e-16 relative, consistent
with double precision convex interpolation. Changed this sanity test to an
explicit 8-epsilon scaled bound. No production algorithm changed for this
failure, and no formal manufactured/transport/energy tolerance changed. Parent
independent raw face acceptance is a separate gate and retains its own norms.
