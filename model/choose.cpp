// A single constrained Qwen3 decision. One line per prompt, no cross-call KV state.
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
#include <sys/resource.h>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1],p);
    if (!model) return 2;
    auto v = llama_model_get_vocab(model);
    auto c = llama_context_default_params();
    c.n_ctx = c.n_batch = 512;
    c.n_threads = c.n_threads_batch = 1;
    auto ctx = llama_init_from_model(model,c);
    if (!ctx) return 3;
    std::vector<llama_token> ids(1024), choices(3);
    for (int j=0;j<3;j++) {
        char letter = 'A'+j;
        if (llama_tokenize(v,&letter,1,&choices[j],1,false,false)!=1) return 4;
    }
    std::cout << "ready" << std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        if (line.empty() || (line[0]!='2' && line[0]!='3')) return 5;
        const int k = line[0]-'0';
        const std::string prompt = "<|im_start|>user\n"+line.substr(1)+
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        int n = llama_tokenize(v,prompt.data(),prompt.size(),ids.data(),ids.size(),true,true);
        if (n<=0) return 6;
        llama_memory_clear(llama_get_memory(ctx),true);
        if (llama_decode(ctx,llama_batch_get_one(ids.data(),n))) return 7;
        auto logits=llama_get_logits_ith(ctx,-1);
        int best=0;
        for(int j=1;j<k;j++) if(logits[choices[j]]>logits[choices[best]]) best=j;
        struct rusage usage{};
        getrusage(RUSAGE_SELF,&usage);
        std::cout << char('A'+best) << " " << n << " " << usage.ru_maxrss;
        for (int j=0;j<k;j++) std::cout << " " << logits[choices[j]];
        std::cout << std::endl;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
