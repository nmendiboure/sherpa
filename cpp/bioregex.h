#ifndef BIOREGEX_H
#define BIOREGEX_H

#include <string>
#include <set>
#include <map>
#include <vector>

std::string reverse_complement(const std::string &sequence);

std::set<std::string> generate_kmers_set(const std::string &sequence, int kmer_size);

std::map<int, std::string> generate_kmers_dict(const std::string &sequence, int kmer_size);

std::vector<std::string> generate_kmers_original(const std::string &sequence, int kmer_size, bool dupkeep = false);

std::map<std::string, std::map<std::string, std::string>> load_fasta(const std::string &fasta_file);

std::vector<int> find_kmers_original(const std::string &sequence, const std::string &kmer);

std::vector<int> find_kmers_find(const std::string &sequence, const std::string &kmer);

std::vector<int> find_kmers_index(const std::string &sequence, const std::string &kmer);

#endif // BIOREGEX_H
