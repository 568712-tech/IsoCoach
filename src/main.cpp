#include "samples/cube_demo.hpp"
#include "samples/pump_station.hpp"

#include <SDL3/SDL_main.h>

#include <cstdio>
#include <exception>
#include <string_view>

int main(int argc, char** argv) {
    try {
        const bool reference = argc == 2 && std::string_view(argv[1]) == "--reference";
        const bool cube = argc == 2 && std::string_view(argv[1]) == "--cube";
        const bool materialTest = argc == 2 && std::string_view(argv[1]) == "--material-test";
        const bool checkBudgets = argc == 3 && std::string_view(argv[2]) == "--check-budgets";
        const bool benchmark = (argc == 2 || checkBudgets) && std::string_view(argv[1]) == "--station-benchmark";
        if (argc != 1 && !reference && !cube && !materialTest && !benchmark) {
            std::fprintf(stderr, "Usage: Diver [--cube | --reference | --material-test | "
                                 "--station-benchmark [--check-budgets]]\n");
            return 1;
        }
        if (cube || reference) {
            return diver::samples::runCubeDemo(reference) ? 0 : 1;
        }
        if (materialTest) return diver::samples::runMaterialTest() ? 0 : 1;
        return diver::samples::runPumpStation(benchmark, checkBudgets) ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Diver: %s\n", error.what());
        return 1;
    }
}
