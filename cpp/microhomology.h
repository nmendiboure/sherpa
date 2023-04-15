#ifndef MICROHOMOLOGY_H
#define MICROHOMOLOGY_H

#include <string>
#include <map>
#include <unordered_map>
#include <vector>
#include <random>
#include "Genome.h"

class MicroHomology {
public:
    MicroHomology(const std::string &sequence, const std::string &uid);

    void compute_frequencies_and_occurrences(const Genome &ref_genome, int bin_size);
    std::string choose_location_within_bin(const std::string &current_bin);
    void write_binary(const std::string& path);
    static MicroHomology read_binary(const std::string& path);

private:
    std::string sequence;
    std::string uid;
    int genome_count;
    std::unordered_map<std::string, int> chr_count;
    std::unordered_map<std::string, std::unordered_map<int, std::pair<std::vector<int>, std::vector<int>>>> chr_bins_pos;
};
