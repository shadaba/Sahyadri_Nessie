use rustc_hash::FxHashSet;

use crate::spherical_trig_funcs::convert_equitorial_to_cartesian;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use rayon::prelude::*;

// Combined function that finds indices and removes target in one go
fn find_indices_in_range(
    sorted_array: &[f64],
    argsort_array: &[usize],
    low_lim: f64,
    up_lim: f64,
    exclude_idx: usize,
) -> Vec<usize> {
    let start_idx = sorted_array.partition_point(|&x| x < low_lim);
    if start_idx >= sorted_array.len() {
        return Vec::new();
    }

    let end_idx = sorted_array.partition_point(|&x| x <= up_lim);
    if start_idx >= end_idx {
        return Vec::new();
    }

    let mut result = Vec::with_capacity(end_idx - start_idx - 1);
    for &idx in &argsort_array[start_idx..end_idx] {
        if idx > exclude_idx {
            result.push(idx);
        }
    }
    result
}

fn argsort<T: PartialOrd>(data: &[T]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..data.len()).collect();
    idx.sort_by(|&i, &j| data[i].partial_cmp(&data[j]).unwrap());
    idx
}

/// Copy of the c++ implementation of the original gama-group finder that we can test against.
pub fn ffl1(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> Vec<(usize, usize)> {
    let n = ra_array.len();

    // Convert (RA, Dec, dist) to 3D Cartesian coordinates.
    let coords: Vec<[f64; 3]> = (0..n)
        .map(|i| convert_equitorial_to_cartesian(&ra_array[i], &dec_array[i]))
        .collect();

    let mut ind = Vec::new();

    for i in 0..(n - 1) {
        for j in (i + 1)..n {
            let ztemp = (linking_lengths_los[i] + linking_lengths_los[j]) * 0.5;
            let zrad = (comoving_distances[i] - comoving_distances[j]).abs();

            if zrad <= ztemp {
                let bgal2 = ((linking_lengths_pos[i] + linking_lengths_pos[j]) * 0.5).powi(2);

                let radproj = (0..3)
                    .map(|k| (coords[i][k] - coords[j][k]).powi(2))
                    .sum::<f64>();

                if radproj <= bgal2 {
                    ind.push((i, j));
                }
            }
        }
    }
    ind
}

// Faster version where we presort the radial direction. Used for testing not production.
pub fn find_links_just_z(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> Vec<(usize, usize)> {
    let n = ra_array.len();

    let coords: Vec<[f64; 3]> = (0..n)
        .map(|i| convert_equitorial_to_cartesian(&ra_array[i], &dec_array[i]))
        .collect();

    let max_los_ll = linking_lengths_los.iter().cloned().fold(f64::NAN, f64::max);

    let mut sorted_distances = comoving_distances.clone();
    sorted_distances.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let dist_argsort = argsort(&comoving_distances);

    // Parallel outer loop
    let results: Vec<(usize, usize)> = (0..(n - 1))
        .into_par_iter()
        .map(|i| {
            let dist_i = comoving_distances[i];
            let lower_lim = dist_i - (max_los_ll + linking_lengths_los[i]) * 0.5;
            let upper_lim = dist_i + (max_los_ll + linking_lengths_los[i]) * 0.5;
            let possible_los_idx =
                find_indices_in_range(&sorted_distances, &dist_argsort, lower_lim, upper_lim, i);

            let mut local_pairs = Vec::new();

            for j in possible_los_idx {
                let average_los_ll = (linking_lengths_los[i] + linking_lengths_los[j]) * 0.5;
                let zrad = (comoving_distances[i] - comoving_distances[j]).abs();

                if zrad <= average_los_ll {
                    let bgal2 = ((linking_lengths_pos[i] + linking_lengths_pos[j]) * 0.5).powi(2);

                    let radproj = (0..3)
                        .map(|k| (coords[i][k] - coords[j][k]).powi(2))
                        .sum::<f64>();

                    if radproj <= bgal2 {
                        local_pairs.push((i, j));
                    }
                }
            }

            local_pairs
        })
        .flatten()
        .collect();

    results
}

/// Find all the connections between all galaxies in a redshift survey.
/// Returns a vector of tuples of (i, j) for galaxy i and j respectively.
/// This can then be used to construct the group catalog.
pub fn find_links(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> Vec<(usize, usize)> {
    let n = ra_array.len();

    let coords: Vec<[f64; 3]> = (0..n)
        .map(|i| convert_equitorial_to_cartesian(&ra_array[i], &dec_array[i]))
        .collect();

    let global_tree = ImmutableKdTree::new_from_slice(&coords);

    let max_los_ll = linking_lengths_los.iter().cloned().fold(f64::NAN, f64::max);

    let mut sorted_distances = comoving_distances.clone();
    sorted_distances.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let dist_argsort = argsort(&comoving_distances);

    // Parallel outer loop
    let results: Vec<(usize, usize)> = (0..(n - 1))
        .into_par_iter()
        // .with_min_len(1023)
        .map(|i| {
            let point = [coords[i][0], coords[i][1], coords[i][2]];
            let dist_i = comoving_distances[i];
            let lower_lim = dist_i - (max_los_ll + linking_lengths_los[i]) * 0.5;
            let upper_lim = dist_i + (max_los_ll + linking_lengths_los[i]) * 0.5;

            let possible_los_idx =
                find_indices_in_range(&sorted_distances, &dist_argsort, lower_lim, upper_lim, i);

            let max_local_pos_ll = {
                let max = possible_los_idx
                    .iter()
                    .map(|&idx| linking_lengths_pos[idx])
                    .reduce(f64::max);
                match max {
                    None => 0.,
                    Some(val) => (val + linking_lengths_pos[i]) * 0.5,
                }
            };

            let global_search =
                global_tree.within_unsorted::<SquaredEuclidean>(&point, max_local_pos_ll.powi(2));
            let global_set: FxHashSet<usize> = global_search
                .iter()
                .filter(|&n| n.item > (i as u64))
                .map(|n| n.item as usize)
                .collect();

            let mut local_pairs = Vec::new();

            possible_los_idx
                .into_iter()
                .filter(|j| global_set.contains(j))
                .for_each(|j| {
                    let average_los_ll = (linking_lengths_los[i] + linking_lengths_los[j]) * 0.5;
                    let zrad = (comoving_distances[i] - comoving_distances[j]).abs();

                    if zrad <= average_los_ll {
                        let bgal2 =
                            ((linking_lengths_pos[i] + linking_lengths_pos[j]) * 0.5).powi(2);

                        let radproj = (0..3)
                            .map(|k| (coords[i][k] - coords[j][k]).powi(2))
                            .sum::<f64>();

                        if radproj <= bgal2 {
                            local_pairs.push((i, j));
                        }
                    }
                });

            local_pairs
        })
        .flatten()
        .collect();

    results
}

/// Find all FoF links with a 3D k-d tree in comoving coordinates (local patch, see PATCHES.md).
///
/// The link test is exactly that of `find_links`: galaxies i and j are linked when
/// |D_i - D_j| <= (los_i + los_j) / 2 and |u_i - u_j| <= (pos_i + pos_j) / 2, with u the unit
/// vectors and pos the angular linking lengths. Candidates come from a 3D ball around each galaxy:
/// x_j - x_i = (D_j - D_i) u_j + D_i (u_j - u_i), so a linked pair has
/// |x_j - x_i| <= (los_i + los_j) / 2 + D_i (pos_i + pos_j) / 2 <= R_i, where R_i uses the largest
/// los and pos of all galaxies within the maximum line-of-sight linking length in distance.
/// Each query touches only galaxies near i, instead of a whole line-of-sight shell of the survey.
pub fn find_links_3d(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> Vec<(usize, usize)> {
    let n = ra_array.len();
    if n < 2 {
        return Vec::new();
    }
    let units: Vec<[f64; 3]> = (0..n)
        .into_par_iter()
        .map(|i| convert_equitorial_to_cartesian(&ra_array[i], &dec_array[i]))
        .collect();
    let points: Vec<[f64; 3]> = units
        .par_iter()
        .zip(comoving_distances.par_iter())
        .map(|(u, d)| [u[0] * d, u[1] * d, u[2] * d])
        .collect();

    // Largest linking lengths in distance bins, to bound the search radius locally.
    let max_los = linking_lengths_los.iter().cloned().fold(0., f64::max);
    let d_max = comoving_distances.iter().cloned().fold(0., f64::max);
    let width = (max_los.max(1.0)).min(d_max.max(1.0));
    let nbins = (d_max / width).floor() as usize + 1;
    let mut bin_los = vec![0.0_f64; nbins];
    let mut bin_pos = vec![0.0_f64; nbins];
    for i in 0..n {
        let b = ((comoving_distances[i] / width).floor() as usize).min(nbins - 1);
        bin_los[b] = bin_los[b].max(linking_lengths_los[i]);
        bin_pos[b] = bin_pos[b].max(linking_lengths_pos[i]);
    }

    let tree = ImmutableKdTree::new_from_slice(&points);

    (0..n)
        .into_par_iter()
        .map(|i| {
            let d_i = comoving_distances[i];
            // a partner j has |D_j - D_i| <= max_los, so it sits within one bin of distance
            let lo = (((d_i - max_los) / width).floor().max(0.)) as usize;
            let hi = (((d_i + max_los) / width).floor() as usize).min(nbins - 1);
            let (mut los_win, mut pos_win) = (0.0_f64, 0.0_f64);
            for b in lo.min(hi)..=hi {
                los_win = los_win.max(bin_los[b]);
                pos_win = pos_win.max(bin_pos[b]);
            }
            let radius = 0.5 * (linking_lengths_los[i] + los_win)
                + d_i * 0.5 * (linking_lengths_pos[i] + pos_win);
            let radius = radius * (1. + 1e-9) + 1e-12;

            let mut local_pairs = Vec::new();
            for nb in tree.within_unsorted::<SquaredEuclidean>(&points[i], radius * radius) {
                let j = nb.item as usize;
                if j <= i {
                    continue;
                }
                let average_los_ll = (linking_lengths_los[i] + linking_lengths_los[j]) * 0.5;
                let zrad = (comoving_distances[i] - comoving_distances[j]).abs();
                if zrad <= average_los_ll {
                    let bgal2 = ((linking_lengths_pos[i] + linking_lengths_pos[j]) * 0.5).powi(2);
                    let radproj = (0..3)
                        .map(|k| (units[i][k] - units[j][k]).powi(2))
                        .sum::<f64>();
                    if radproj <= bgal2 {
                        local_pairs.push((i, j));
                    }
                }
            }
            local_pairs
        })
        .flatten()
        .collect()
}

#[cfg(test)]
mod tests {
    use std::iter::zip;

    use super::*;

    #[test]
    fn faster_links() {
        // These functions should be better benchmarked in the R code reading in the
        // old gama data.

        // Doesn't really matter what we put here. They have to match FFL1 exactly.
        // 3 2 1 group set up.
        let ra_array = vec![20., 20., 20., -20., -20., 0.];
        let dec_array = vec![-50., -50., -50., 50., 50., 75.];
        let comoving_distances = vec![100., 100., 100., 20., 20., 200.];
        let linking_lengths_pos = vec![0.06; 6];
        let linking_lengths_los = vec![18.; 6];

        let classic_links = ffl1(
            ra_array.clone(),
            dec_array.clone(),
            comoving_distances.clone(),
            linking_lengths_pos.clone(),
            linking_lengths_los.clone(),
        );
        let new_links = find_links(
            ra_array.clone(),
            dec_array.clone(),
            comoving_distances.clone(),
            linking_lengths_pos.clone(),
            linking_lengths_los.clone(),
        );
        for (new, classic) in zip(new_links, classic_links) {
            assert_eq!(new.0, classic.0);
            assert_eq!(new.1, classic.1);
        }
    }

    #[test]
    fn argsort_simple() {
        let data = [5., 3., 4., 1., 3.];
        let answer: [usize; 5] = [3, 1, 4, 2, 0];
        let result = argsort(&data);
        for (a, r) in zip(answer, result) {
            assert_eq!(a, r)
        }
    }

    #[test]
    fn test_find_indices_in_range() {
        let _data = [5., 3., 4., 1., 3., 0., 10.];
        let ans = [4];
        let data_sorted = [0., 1., 3., 3., 4., 5., 10.];
        let argsort = [5, 3, 1, 4, 2, 0, 6];
        let lower_lim = 3.;
        let upper_lim = 6.;

        let idx = find_indices_in_range(&data_sorted, &argsort, lower_lim, upper_lim, 2);
        assert_eq!(idx, &ans);
    }

    #[test]
    fn links_3d_match_find_links() {
        // pseudo-random catalogue with clustered pairs and varied linking lengths
        let n = 3000;
        let mut seed: u64 = 12345;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut ra, mut dec, mut d, mut pos, mut los) = (vec![], vec![], vec![], vec![], vec![]);
        for k in 0..n {
            let (r0, d0, c0) = if k % 3 == 0 || ra.is_empty() {
                (100. + 20. * rnd(), -10. + 20. * rnd(), 50. + 600. * rnd())
            } else {
                let p = ra.len() - 1;
                (ra[p] + 0.05 * (rnd() - 0.5), dec[p] + 0.05 * (rnd() - 0.5), d[p] + 3. * (rnd() - 0.5))
            };
            ra.push(r0);
            dec.push(d0);
            d.push(c0);
            let p = (0.3 + 1.5 * rnd()) / c0;
            pos.push(p);
            los.push(p * c0 * (5. + 30. * rnd()));
        }
        let mut a = find_links(ra.clone(), dec.clone(), d.clone(), pos.clone(), los.clone());
        let mut b = find_links_3d(ra, dec, d, pos, los);
        a.sort();
        b.sort();
        assert!(a.len() > 100);
        assert_eq!(a, b);
    }
}
