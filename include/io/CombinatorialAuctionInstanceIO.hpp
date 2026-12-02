#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

#include "problems/CombinatorialAuction.hpp"

/*
 * Combinatorial auction instances in the layout of the OR-Library set
 * cover files (io/SetCoverInstanceIO.hpp), the items taking the place of
 * the rows and the bids of the columns: the number of items and of bids,
 * the price of every bid, then for every item the number of bids that ask
 * for it followed by those bids, numbered from 1. Files are named
 * NAME.cauc.
 */
extern const char* const COMBINATORIAL_AUCTION_INSTANCE_EXTENSION;

// The .cauc files of a directory (not of its subdirectories), in name
// order. Throws std::filesystem::filesystem_error if it cannot be read.
std::vector<std::filesystem::path> listCombinatorialAuctionInstances(
    const std::filesystem::path& directory
);

// Reads and validates an instance (see
// validateCombinatorialAuctionInstance()).
bool readCombinatorialAuctionInstance(
    std::istream& input,
    CombinatorialAuctionInstance& instance,
    std::string& errorMessage
);

bool writeCombinatorialAuctionInstance(
    std::ostream& output,
    const CombinatorialAuctionInstance& instance,
    std::string& errorMessage
);
