#include "microhomology.h"
#include "bioregex.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>

MicroHomology::MicroHomology(const std::string& sequence, const std::string& uid)
    : sequence(sequence), uid(uid), genome_count(0) {}

void MicroHomology::compute_frequencies_and_occurrences(const Genome& ref_genome, int bin_size) {
    int genome_count = 0;
    std::unordered_map<std::string, int> chr_count;
    std::unordered_map<std::string, std::unordered_map<int, std::pair<std::vector<int>, std::vector<int>>>> chr_bins_pos;

    for (const auto& chr_entry : ref_genome.get_chr_sequences()) {
        const std::string& chr_name = chr_entry.first;
        const auto& chr_sequences = chr_entry.second;
        int chr_counter = 0;

        int nb_bins = chr_sequences[0].size() / bin_size + 1;
        for (int ii_bin = 0; ii_bin < nb_bins; ++ii_bin) {
            int start = ii_bin * bin_size;
            int stop = (ii_bin + 1) * bin_size;
            std::string bin_seq = chr_sequences[0].substr(start, stop + 8);
            std::string bin_rc_seq = chr_sequences[1].substr(start, stop + 8);

            std::vector<int> pos = find_kmers_index(bin_seq, sequence);
            std::vector<int> rc_pos = find_kmers_index(bin_rc_seq, sequence);
            int bin_counter = pos.size() + rc_pos.size();

            if (bin_counter > 0) {
                chr_bins_pos[chr_name][start] = std::make_pair(pos, rc_pos);
                chr_counter += bin_counter;
            }
        }

        chr_count[chr_name] = chr_counter;
        genome_count += chr_counter;
    }

    this->genome_count = genome_count;
    this->chr_count = chr_count;
    this->chr_bins_pos = chr_bins_pos;
}

std::string MicroHomology::choose_location_within_bin(const std::string& current_bin) {
    std::unordered_map<std::string, int> all_candidates;
    std::string chr_id;
    int bin_start, bin_end;

    std::istringstream iss(current_bin);
    std::getline(iss, chr_id, '_');
    iss >> bin_start >> bin_end;

    const auto& candidates_5_to_3 = chr_bins_pos[chr_id][bin_start].first;
    const auto& candidates_3_to_5 = chr_bins_pos[chr_id][bin_start].second;

    for (const auto& pos : candidates_5_to_3) {
        all_candidates["5to3"] = pos;
    }
    for (const auto& pos : candidates_3_to_5) {
        all_candidates["3to5"] = pos;
    }

    std::string strand_direction;
    int bin_location;
    if (!all_candidates.empty()) {
        auto it = all_candidates.begin();
        std::advance(it, std::rand() % all_candidates.size());
        strand_direction = it->first;
        bin_location = it->second;
    } else {
        // If no candidates are found, return an empty string
        return "";
    }

    std::ostringstream location_stream;
    location_stream << chr_id << "_" << strand_direction << "_" << (bin_start + bin_location);
    return location_stream.str();
}


void MicroHomology::write_binary(const std::string& path) {
    std::ofstream output_file(path, std::ios::binary);
    if (!output_file.is_open()) {
        std::cerr << "Error opening output file: " << path << std::endl;
        return;
    }

    cereal::BinaryOutputArchive output_archive(output_file);
    output_archive(*this);
    output_file.close();
}

MicroHomology MicroHomology::read_binary(const std::string& path) {
    std::ifstream input_file(path, std::ios::binary);
    if (!input_file.is_open()) {
        std::cerr << "Error opening input file: " << path << std::endl;
        throw std::runtime_error("Error opening input file: " + path);
    }

    cereal::BinaryInputArchive input_archive(input_file);
    MicroHomology microhomology;
    input_archive(microhomology);
    input_file.close();

    return microhomology;
}