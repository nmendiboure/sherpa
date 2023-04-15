#include <iostream>
#include <cstdlib>
#include <boost/filesystem.hpp>
#include "utils.h"

// Function to create a new array with the specified range around each element of the input array
Eigen::ArrayXi varange(const Eigen::ArrayXi &x, int n) {
    Eigen::ArrayXi res = Eigen::ArrayXi::Zero(x.size() * (2 * n + 1));
    for (int i = 0; i < x.size(); ++i) {
        for (int j = -n; j <= n; ++j) {
            res[i * (2 * n + 1) + (j + n)] = x[i] + j;
        }
    }
    return res;
}

// Function to find the nearest value in the array, according to the specified mode
double find_nearest(const Eigen::VectorXd &array, double key, const std::string &mode, int maxi, int mini) {
    double nearest_value;
    if (mode == "upper") {
        nearest_value = maxi;
        for (double value : array) {
            if (value > key && value < nearest_value) {
                nearest_value = value;
            }
        }
    } else if (mode == "lower") {
        nearest_value = mini;
        for (double value : array) {
            if (value < key && value > nearest_value) {
                nearest_value = value;
            }
        }
    } else {
        nearest_value = array[0];
        double min_diff = std::abs(array[0] - key);
        for (double value : array) {
            double diff = std::abs(value - key);
            if (diff < min_diff) {
                min_diff = diff;
                nearest_value = value;
            }
        }
    }
    return nearest_value;
}

// Function to find the key in the map, given a value
template<typename TKey, typename TValue>
TKey get_key_from_value(const std::map<TKey, TValue> &dict, const TValue &value) {
    for (const auto &pair : dict) {
        if (pair.second == value) {
            return pair.first;
        }
    }
    return TKey(); // Return a default-constructed TKey if the value is not found
}

// Function to uncompress a tar.bz2 file using the shell tar command
void uncompress_genome(const std::string &path) {
    boost::filesystem::path genome_dir = boost::filesystem::path(path) / "yeast-genome";
    boost::filesystem::path archive_file = boost::filesystem::path(path) / "yeast-genome.tar.bz2";

    // Check if the genome directory exists, if not, uncompress the tar.bz2 file
    if (!boost::filesystem::exists(genome_dir)) {
        std::string command = "tar -xjf " + archive_file.string() + " -C " + path;
        int result = std::system(command.c_str());
        // Check for errors during tar command execution
        if (result != 0) {
            std::cerr << "Error executing tar command. Return code: " << result << std::endl;
            exit(1);
        }
    }
}