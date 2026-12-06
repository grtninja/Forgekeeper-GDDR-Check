#include "gddrbench/common.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        const auto options = gddrbench::parse_options(argc, argv, true);
        if (options.help) {
            std::cout << gddrbench::usage(true);
            return 0;
        }
        gddrbench::emit_text(
            gddrbench::build_plan_json(options, "cpu_only_plan_no_cuda_link"),
            options.output_path);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "forgegpu_gddr_plan: " << error.what() << '\n';
        return 2;
    }
}
