#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

#include "problems/SetCover.hpp"

/*
 * Set cover instances in the format of the OR-Library (Beasley): the
 * number of rows and of columns, the cost of every column, then for every
 * row the number of columns that cover it followed by those columns,
 * numbered from 1. Numbers are separated by any white space. Files are
 * named NAME.scp.
 */
extern const char* const SET_COVER_INSTANCE_EXTENSION;

// The .scp files of a directory (not of its subdirectories), in name
// order. Throws std::filesystem::filesystem_error if it cannot be read.
std::vector<std::filesystem::path> listSetCoverInstances(
    const std::filesystem::path& directory
);

// Reads and validates an instance (see validateSetCoverInstance()).
bool readSetCoverInstance(
    std::istream& input,
    SetCoverInstance& instance,
    std::string& errorMessage
);

bool writeSetCoverInstance(
    std::ostream& output,
    const SetCoverInstance& instance,
    std::string& errorMessage
);
