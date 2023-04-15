#include "Genome.h"

// Constructor
Genome::Genome(const std::string &name, const std::string &read_format, const std::string &description)
    : name(name), description(description), read_format(read_format) {}

// Import chromosome sequences from a file
void Genome::import_chr_sequences(const std::string &path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    std::string line, chr_id, seq, rc_seq;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        if (line[0] == '>') {
            if (!chr_id.empty() && !seq.empty()) {
                rc_seq = bioreg::reverse_complement(seq);
                chr_sequences.emplace(chr_id, std::make_pair(seq, rc_seq));
            }
            chr_id = line.substr(1);
            seq.clear();
        } else {
            seq += line;
        }
    }

    if (!chr_id.empty() && !seq.empty()) {
        rc_seq = bioreg::reverse_complement(seq);
        chr_sequences.emplace(chr_id, std::make_pair(seq, rc_seq));
    }
}

// Save the Genome object to a binary file using Boost serialization
void Genome::write_binary(const std::string &path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    boost::archive::binary_oarchive oa(ofs);
    oa << *this;
}

// Load a Genome object from a binary file using Boost serialization
Genome Genome::read_binary(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    boost::archive::binary_iarchive ia(ifs);
    Genome genome;
    ia >> genome;
    return genome;
}
