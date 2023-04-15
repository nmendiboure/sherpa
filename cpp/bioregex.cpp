#include "bioregex.h"
#include <regex>
#include <stdexcept>
#include <fstream>

std::string reverse_complement(const std::string &sequence) {
    std::string rev_comp;
    rev_comp.reserve(sequence.size());
    for (auto it = sequence.rbegin(); it != sequence.rend(); ++it) {
        switch (*it) {
            case 'A': case 'a': rev_comp += 'T'; break;
            case 'T': case 't': rev_comp += 'A'; break;
            case 'C': case 'c': rev_comp += 'G'; break;
            case 'G': case 'g': rev_comp += 'C'; break;
            default: throw std::invalid_argument("Invalid base in sequence");
        }
    }
    return rev_comp;
}

std::set<std::string> generate_kmers_set(const std::string &sequence, int kmer_size) {
    std::set<std::string> kmers;
    for (size_t i = 0; i <= sequence.size() - kmer_size; ++i) {
        kmers.insert(sequence.substr(i, kmer_size));
    }
    return kmers;
}

std::map<int, std::string> generate_kmers_dict(const std::string &sequence, int kmer_size) {
    std::map<int, std::string> kmers;
    for (size_t i = 0; i <= sequence.size() - kmer_size; ++i) {
        kmers[i] = sequence.substr(i, kmer_size);
    }
    return kmers;
}

std::vector<std::string> generate_kmers_original(const std::string &sequence, int kmer_size, bool dupkeep) {
    std::vector<std::string> kmers;
    int start = kmer_size - 1;
    for (size_t i = start; i < sequence.size(); ++i) {
        std::string current_micro_seq = sequence.substr(i - start, kmer_size);
        if (dupkeep) {
            if (std::find(kmers.begin(), kmers.end(), current_micro_seq) == kmers.end()) {
                kmers.push_back(current_micro_seq);
            }
        } else {
            kmers.push_back(current_micro_seq);
        }
    }
    return kmers;
}

std::map<std::string, std::map<std::string, std::string>> load_fasta(const std::string &fasta_file) {
    std::map<std::string, std::map<std::string, std::string>> fasta_dict;
    std::ifstream file(fasta_file);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + fasta_file);
    }

    std::string line, chr_id, seq;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        if (line[0] == '>') {
            if (!chr_id.empty() && !seq.empty()) {
                fasta_dict[chr_id] = {{"5to3", seq}, {"3to5", reverse_complement(seq)}};
            }
            chr_id = line.substr(1);
            seq.clear();
        } else {
            seq += line;
        }
    }

    if (!chr_id.empty() && !seq.empty()) {
        fasta_dict[chr_id] = {{"5to3", seq}, {"3to5", reverse_complement(seq)}};
    }

    return fasta_dict;
}

std::vector<int> find_kmers_original(const std::string &sequence, const std::string &kmer) {
    std::vector<int> positions;
    std::regex pattern("(?=(" + kmer + "))");
    for (std::sregex_iterator it = std::sregex_iterator(sequence.begin(), sequence.end(), pattern); it != std::sregex_iterator(); ++it) {
        positions.push_back(it->position());
    }
    return positions;
}

std::vector<int> find_kmers_find(const std::string &sequence, const std::string &kmer) {
    std::vector<int> positions;
    size_t current = 0;
    while (current < sequence.size()) {
        size_t index = sequence.find(kmer, current);
        if (index == std::string::npos) {
            break;
        }
        positions.push_back(index);
        current = index + 1;
    }
    return positions;
}

std::vector<int> find_kmers_index(const std::string &sequence, const std::string &kmer) {
    std::vector<int> positions;
    size_t current = 0;
    while (current < sequence.size()) {
        size_t index = sequence.find(kmer, current);
        if (index == std::string::npos) {
            break;
        }
        positions.push_back(index);
        current = index + 1;
    }
    return positions;
}
