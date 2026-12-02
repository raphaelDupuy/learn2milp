#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "instances/InstanceMetadata.hpp"
#include "problems/MIS.hpp"
#include "problems/Problem.hpp"

struct LoadedMISInstance
{
    MISInstance instance;
    InstanceMetadata metadata;
};

bool loadMISInstance(
    const std::filesystem::path& instancePath,
    LoadedMISInstance& loadedInstance,
    std::string& errorMessage
);

// Loads an instance of the given problem: a .mis file and its metadata
// (loadMISInstance()) for the problems posed on a graph, a .scp file for
// the set cover, a .cauc file for the combinatorial auction.
bool loadProblemInstance(
    ProblemType type,
    const std::filesystem::path& instancePath,
    ProblemInstance& instance,
    std::string& errorMessage
);

// The instance files of the problem in a directory (not in its
// subdirectories), in name order. Throws std::filesystem::filesystem_error
// if it cannot be read.
std::vector<std::filesystem::path> listProblemInstances(
    ProblemType type,
    const std::filesystem::path& directory
);
