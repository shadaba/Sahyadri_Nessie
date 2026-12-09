# Local patches to fof 0.1.16 (crates.io, MIT, Trystan Lambert)

Vendored so the group finder can be changed alongside Nessie.

1. `group_properties.rs::calculate_group_properties`: group members are bucketed once with a
   hash map instead of rescanning every galaxy for each group. Same output, O(N) instead of
   O(N_gal * N_groups) (66 s -> see validation notes for 1M galaxies / 50k groups).
2. `link_finder.rs::find_links_3d` (new, used by Nessie's `fof_links_fast`): candidate pairs from a
   3D k-d tree in comoving coordinates with a rigorous per-galaxy radius, then the same link test
   as `find_links`. `find_links` scans a whole line-of-sight shell of the survey for every galaxy,
   which grows with survey area. Test `links_3d_match_find_links` checks identical output.
3. `bijectivity.rs::bijcheck` (S-score): the valid-group lookup is a hash set instead of a linear
   `Vec::contains` per galaxy, and group members are bucketed once instead of rescanning all
   galaxies per group. Same iteration order, so the same floating-point result.
4. `bijectivity.rs::bijcheck`: the best-matching group was chosen while iterating a std `HashMap`,
   whose order is random per process, so ties in f1*f2 made S_total vary run to run (~1e-5). The
   candidates are now visited in group-id order (lowest id wins ties), so S_total is deterministic.
