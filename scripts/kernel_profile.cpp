// Optional, intrusive Kokkos Tools run. Global fencing makes GPU callback timing real.
// It is kept separate from the unfenced five-repeat performance measurements.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include "impl/Kokkos_Profiling_C_Interface.h"
namespace {using Clock=std::chrono::steady_clock;struct Active{std::string name;Clock::time_point start;};std::map<uint64_t,Active>active;std::map<std::string,std::pair<uint64_t,double>>totals;uint64_t next=0;}
extern "C" {
void kokkosp_request_tool_settings(const uint32_t,Kokkos_Tools_ToolSettings*s){s->requires_global_fencing=true;}
void kokkosp_begin_parallel_for(const char*name,const uint32_t,uint64_t*id){*id=++next;active[*id]={std::string("for:")+name,Clock::now()};}
void kokkosp_end_parallel_for(uint64_t id){auto a=active.at(id);auto&t=totals[a.name];++t.first;t.second+=std::chrono::duration<double>(Clock::now()-a.start).count();active.erase(id);}
void kokkosp_begin_parallel_reduce(const char*name,const uint32_t,uint64_t*id){kokkosp_begin_parallel_for(name,0,id);active[*id].name=std::string("reduce:")+name;}
void kokkosp_end_parallel_reduce(uint64_t id){kokkosp_end_parallel_for(id);}
void kokkosp_finalize_library(){const char*dir=std::getenv("MAP_PROFILE_DIR");std::ofstream f(std::string(dir?dir:".")+"/kernel_profile_"+std::to_string(getpid())+".csv");f<<"name,calls,globally_fenced_seconds\n";for(auto&t:totals)f<<t.first<<","<<t.second.first<<","<<t.second.second<<"\n";}
}
