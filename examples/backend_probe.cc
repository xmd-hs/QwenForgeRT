#include "aicraft/cuda_backend.h"
#include "aicraft/dispatch.h"
#include <iostream>
int main(){auto b=aicraft::create_cuda_backend();aicraft::TensorSpec good{0,0,2,128,true},bad{0,1,2,128,true};auto p=aicraft::choose_backend(*b,"Attention",good);auto f=aicraft::choose_backend(*b,"Attention",bad);std::cout<<"backend="<<b->name()<<" attention="<<p.backend<<" invalid_device_fallback="<<f.fallback<<"\n";return 0;}
