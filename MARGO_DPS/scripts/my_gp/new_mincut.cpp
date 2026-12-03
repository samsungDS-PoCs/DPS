#include <iostream>
#include <mincut.h>
#include <string>

int main( int argc, char *argv[]) {

    if( argc < 3 || argc > 6) {
        std::cerr << "usage: new_mincut <index_path_prefix> <base_file> [data_type]"
                     " [gamma] [fill_fallback]" << std::endl;
        std::cerr << "  data_type    : float (default) | uint8 | int8" << std::endl;
        std::cerr << "  gamma        : page cohesion, in (0, 1]. 1.0 (default) ="
                     " original MARGO." << std::endl;
        std::cerr << "                 Lower values discount page members more than"
                     " two hops" << std::endl;
        std::cerr << "                 from a candidate, so a page stops growing into"
                     " a long chain." << std::endl;
        std::cerr << "  fill_fallback: 0 (default) | 1. When a page's one-hop boundary"
                     " runs" << std::endl;
        std::cerr << "                 out, reach one hop further instead of leaving"
                     " the page" << std::endl;
        std::cerr << "                 half empty. Off by default so that"
                     " gamma=1,fallback=0" << std::endl;
        std::cerr << "                 reproduces the original layout exactly."
                  << std::endl;
        return 0;
    }
    std::string index_path;
    std::string weight_path;
    std::string disk_path;
    std::string partition_path;
    std::string reverse_path;
    std::string undirect_path;
    std::string edge_path;
    index_path = (std::string)argv[1] + "_mem.index";
    weight_path = (std::string)argv[1] + "_mem.index.weights";
    disk_path = (std::string)argv[1] + "_disk.index";
    partition_path = (std::string)argv[1] + "_partition.bin";
    reverse_path = (std::string)argv[1] + "_reverse.index";
    undirect_path = (std::string)argv[1] +"_undirect.index";
    edge_path = (std::string)argv[1] + "_sorted.edge";

    std::string base_path;
    base_path = (std::string)argv[2];

    std::string data_type = (argc >= 4) ? (std::string)argv[3] : "float";
    float gamma = (argc >= 5) ? std::stof( argv[4]) : 1.0f;
    if( gamma <= 0.0f || gamma > 1.0f) {
        std::cerr << "gamma must be in (0, 1]; got " << gamma << std::endl;
        return -1;
    }
    bool fill_fallback = (argc >= 6) ? (std::stoi( argv[5]) != 0) : false;
    std::cout << "page cohesion gamma = " << gamma
              << ", fill_fallback = " << (fill_fallback ? "on" : "off")
              << ((gamma == 1.0f && !fill_fallback) ? "   (original MARGO)" : "")
              << std::endl;

    auto begin_time = std::chrono::high_resolution_clock::now();
    mincut *instance = new mincut();

    instance->load_meta_data( disk_path);
    instance->load_index_graph( index_path);
    instance->partition( base_path, 256, data_type, gamma, fill_fallback,
                         (std::string) argv[1] + "_kmeans_labels.bin");
    instance->save_partition( partition_path);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>( end_time - begin_time);
    std::cout << "mincut partition cost " << duration.count() << "s" << std::endl;
    delete instance;

    return 0;
}
