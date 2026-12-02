#include "io/CombinatorialAuctionInstanceIO.hpp"

#include <algorithm>
#include <utility>

#include "io/SetCoverInstanceIO.hpp"

const char* const COMBINATORIAL_AUCTION_INSTANCE_EXTENSION = ".cauc";

std::vector<std::filesystem::path> listCombinatorialAuctionInstances(
    const std::filesystem::path& directory
)
{
    std::vector<std::filesystem::path> instances;

    for (const auto& entry : std::filesystem::directory_iterator(directory))
    {
        if (entry.is_regular_file()
            && entry.path().extension() == COMBINATORIAL_AUCTION_INSTANCE_EXTENSION)
        {
            instances.push_back(entry.path());
        }
    }

    std::sort(instances.begin(), instances.end());
    return instances;
}

// The layout and the conditions on the numbers are those of the set cover
// files, so their reader does the work; its messages call the items rows
// and the bids columns.
bool readCombinatorialAuctionInstance(
    std::istream& input,
    CombinatorialAuctionInstance& instance,
    std::string& errorMessage
)
{
    SetCoverInstance read;

    if (!readSetCoverInstance(input, read, errorMessage))
    {
        errorMessage += " (items are rows, bids are columns)";
        return false;
    }

    instance.prices = std::move(read.costs);
    instance.items = std::move(read.rows);
    return true;
}

bool writeCombinatorialAuctionInstance(
    std::ostream& output,
    const CombinatorialAuctionInstance& instance,
    std::string& errorMessage
)
{
    if (!validateCombinatorialAuctionInstance(instance, errorMessage))
        return false;

    return writeSetCoverInstance(
        output, SetCoverInstance{instance.prices, instance.items}, errorMessage);
}
