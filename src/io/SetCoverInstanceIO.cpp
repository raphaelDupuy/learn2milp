#include "io/SetCoverInstanceIO.hpp"

#include <algorithm>
#include <istream>
#include <limits>
#include <ostream>
#include <sstream>

const char* const SET_COVER_INSTANCE_EXTENSION = ".scp";

std::vector<std::filesystem::path> listSetCoverInstances(
    const std::filesystem::path& directory
)
{
    std::vector<std::filesystem::path> instances;

    for (const auto& entry : std::filesystem::directory_iterator(directory))
    {
        if (entry.is_regular_file()
            && entry.path().extension() == SET_COVER_INSTANCE_EXTENSION)
        {
            instances.push_back(entry.path());
        }
    }

    std::sort(instances.begin(), instances.end());
    return instances;
}

namespace
{
// Largest number of rows or columns accepted, against corrupt headers.
constexpr long long MAX_DIMENSION = 100000000;

bool readCount(std::istream& input, long long& value)
{
    return static_cast<bool>(input >> value) && value >= 0
        && value <= MAX_DIMENSION;
}
} // namespace

bool readSetCoverInstance(
    std::istream& input,
    SetCoverInstance& instance,
    std::string& errorMessage
)
{
    long long rows = 0;
    long long columns = 0;

    if (!readCount(input, rows) || !readCount(input, columns))
    {
        errorMessage = "the header must give the numbers of rows and columns.";
        return false;
    }

    SetCoverInstance read;
    read.costs.resize(static_cast<std::size_t>(columns));
    read.rows.resize(static_cast<std::size_t>(rows));

    for (long long j = 0; j < columns; ++j)
    {
        if (!(input >> read.costs[j]))
        {
            errorMessage = "missing cost of column " + std::to_string(j + 1) + ".";
            return false;
        }
    }

    for (long long r = 0; r < rows; ++r)
    {
        long long count = 0;

        if (!readCount(input, count) || count > columns)
        {
            errorMessage = "missing or invalid number of columns of row "
                + std::to_string(r + 1) + ".";
            return false;
        }

        read.rows[r].resize(static_cast<std::size_t>(count));

        for (long long k = 0; k < count; ++k)
        {
            long long column = 0;

            if (!(input >> column) || column < 1 || column > columns)
            {
                errorMessage = "invalid column in row " + std::to_string(r + 1)
                    + ": columns are numbered from 1 to "
                    + std::to_string(columns) + ".";
                return false;
            }

            read.rows[r][k] = static_cast<int>(column - 1);
        }
    }

    std::string extra;

    if (input >> extra)
    {
        errorMessage = "unexpected data after the last row.";
        return false;
    }

    if (!validateSetCoverInstance(read, errorMessage))
        return false;

    instance = std::move(read);
    return true;
}

bool writeSetCoverInstance(
    std::ostream& output,
    const SetCoverInstance& instance,
    std::string& errorMessage
)
{
    if (!validateSetCoverInstance(instance, errorMessage))
        return false;

    std::ostringstream text;
    text.precision(std::numeric_limits<double>::max_digits10);
    text << instance.rows.size() << ' ' << instance.costs.size() << '\n';

    for (std::size_t j = 0; j < instance.costs.size(); ++j)
        text << instance.costs[j] << (j % 20 == 19 || j + 1 == instance.costs.size() ? '\n' : ' ');

    for (const auto& row : instance.rows)
    {
        text << row.size() << '\n';

        for (std::size_t k = 0; k < row.size(); ++k)
            text << row[k] + 1 << (k % 20 == 19 || k + 1 == row.size() ? '\n' : ' ');
    }

    output << text.str();

    if (!output)
    {
        errorMessage = "could not write the instance.";
        return false;
    }

    return true;
}
