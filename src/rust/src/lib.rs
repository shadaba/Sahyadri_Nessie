use extendr_api::prelude::*;
use fof::Cosmology;
use fof::bijectivity::s_score;
use fof::completeness::{PositionCatalog, calculate_completeness};
use fof::group_properties::GroupedGalaxyCatalog;
use fof::link_finder::{ffl1, find_links, find_links_3d};
use fof::stats::harmonic_mean;
use randoms::generate_randoms;
use rayon::prelude::*;
use std::f64;

/// Calculate the hubble constant at different redshifts.
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @returns Multiple H(z) for different z.
/// @export
#[extendr]
fn h_at_z(redshift_array: Vec<f64>, omega_m: f64, omega_k: f64, omega_l: f64, h0: f64) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    redshift_array
        .par_iter()
        .map(|z| cosmo.h_at_z(*z))
        .collect()
}

/// Generates random redshifts to model the n(z) without underlying LSS.
/// @param redshifts Redshifts from the survey.
/// @param mags Magnitudes from the survey.
/// @param z_lim The maximum z over which to confine all calculations.
/// @param maglim The magnitude limit of the survey.
/// @param n_clone The number of times more the randoms catalogue should be
/// @param iterations The number of iterations to iteratively iterate. (5-10 should be plenty)
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
#[extendr]
fn gen_randoms(
    redshifts: Vec<f64>,
    mags: Vec<f64>,
    z_lim: f64,
    maglim: f64,
    n_clone: i32,
    iterations: i32,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = randoms::cosmology::Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    generate_randoms(redshifts, mags, z_lim, maglim, n_clone, iterations, cosmo)
}

/// Calculates multiple comoving distances for multiple redshifts.
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @return multiple comoving distance in Mpc.
/// @export
#[extendr]
fn comoving_distances_at_z(
    redshift_array: Vec<f64>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    redshift_array
        .par_iter()
        .map(|z| cosmo.comoving_distance(*z))
        .collect()
}

/// Redshift at some given comoving distances in Mpc.
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @export
#[extendr]
fn z_at_comoving_distances(
    distances: Vec<f64>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    distances
        .par_iter()
        .map(|d| cosmo.inverse_codist(*d))
        .collect()
}

/// Calculate the Rvir from a given mass for a range of redshift values.
/// @param max_solar_mass The maximum viral mass in solar masses for the viral radii.
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @export
#[extendr]
fn calculate_max_rvirs(
    max_solar_mass: f64,
    redshift_array: Vec<f64>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    redshift_array
        .par_iter()
        .map(|z| cosmo.mvir_to_rvir(max_solar_mass, *z))
        .collect()
}

/// Calculate the Sigma from a given mass for a range of redshift values.
/// @param max_solar_mass The maximum viral mass in solar masses for the viral radii.
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @export
#[extendr]
fn calculate_max_sigmas(
    max_solar_mass: f64,
    redshift_array: Vec<f64>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    redshift_array
        .par_iter()
        .map(|z| cosmo.mvir_to_sigma(max_solar_mass, *z))
        .collect()
}

/// Distance modulus.
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @returns The distance modulus for the given array of redshifts.
/// @export
#[extendr]
fn distance_modulus(
    redshift_array: Vec<f64>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    redshift_array
        .par_iter()
        .map(|&z| cosmo.distance_modulus(z))
        .collect()
}

/// differential_comoving_volume
/// @param redshift_array an array of multiple redshift values.
/// @param omega_m Mass density (often 0.3 in LCDM).
/// @param omega_k Effective mass density of relativistic particles (often 0. in LCDM).
/// @param omega_l Effective mass density of dark energy (often 0.7 in LCDM).
/// @param h0 H0 = 100 * h.
/// @returns The distance modulus for the given array of redshifts.
/// @export
#[extendr]
fn diff_covol(
    redshift_array: Vec<f64>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> Vec<f64> {
    let cosmo = Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    redshift_array
        .par_iter()
        .map(|&z| cosmo.differential_comoving_distance(z))
        .collect()
}

/// finding the links between all galaxies in a brute force way.
/// @description
/// `fof_links_aaron` will determine all connections between galaxies in a survey and return the pairs.
/// @param ra Array of right ascension values.
/// @param dec Array of declination values.
/// @param comoving_distances Array of comoving distances in Mpc.
/// @param linking_lengths An array of individual scaled linking lengths for each galaxy (ignoring r0 and b0).
/// @param b0 The plane-of-sky constant to be scaled.
/// @param r0 The line-of-sight constant to be scaled.
/// @return A dataframe-like object of tuples which represent the link between galaxies (i, j) if they exist.
/// @export
#[extendr]
fn fof_links_aaron(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> List {
    let links = ffl1(
        ra_array,
        dec_array,
        comoving_distances,
        linking_lengths_pos,
        linking_lengths_los,
    );
    let i_vec: Vec<usize> = links.iter().map(|(x, _)| *x + 1).collect(); // + 1 for R idx
    let j_vec: Vec<usize> = links.iter().map(|(_, y)| *y + 1).collect();
    list![i = i_vec, j = j_vec]
}

/// finding the links between all galaxies in a brute force way.
/// @description
/// `fof_links_fast` will determine all connections between galaxies in a survey and return the pairs.
/// @param ra Array of right ascension values.
/// @param dec Array of declination values.
/// @param comoving_distances Array of comoving distances in Mpc.
/// @param linking_lengths An array of individual scaled linking lengths for each galaxy (ignoring r0 and b0).
/// @param b0 The plane-of-sky constant to be scaled.
/// @param r0 The line-of-sight constant to be scaled.
/// @return A dataframe-like object of tuples which represent the link between galaxies (i, j) if they exist.
/// @export
#[extendr]
fn fof_links_fast(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> List {
    // 3D k-d tree search (vendored fof patch); same links as `find_links`, much faster.
    let links = find_links_3d(
        ra_array,
        dec_array,
        comoving_distances,
        linking_lengths_pos,
        linking_lengths_los,
    );
    let i_vec: Vec<usize> = links.iter().map(|(x, _)| *x + 1).collect(); // + 1 for R idx
    let j_vec: Vec<usize> = links.iter().map(|(_, y)| *y + 1).collect();
    list![i = i_vec, j = j_vec]
}

/// Group ids straight from the linking lengths: 3D k-d tree links, then connected components with
/// union-find. Groups are numbered 1..K in order of their lowest-index member; galaxies in no
/// group get -1.
/// @param ra_array Array of right ascension values.
/// @param dec_array Array of declination values.
/// @param comoving_distances Array of comoving distances in Mpc.
/// @param linking_lengths_pos Angular linking length of every galaxy.
/// @param linking_lengths_los Line-of-sight linking length of every galaxy.
/// @return Integer group id per galaxy.
/// @export
#[extendr]
fn fof_group_ids(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> Vec<i32> {
    let n = ra_array.len();
    let links = find_links_3d(
        ra_array,
        dec_array,
        comoving_distances,
        linking_lengths_pos,
        linking_lengths_los,
    );
    components_from_links(n, &links)
}

fn components_from_links(n: usize, links: &[(usize, usize)]) -> Vec<i32> {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(a, b) in links {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            // keep the lower index as root so numbering follows the lowest member
            if ra < rb { parent[rb] = ra } else { parent[ra] = rb }
        }
    }
    let mut size = vec![0u32; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        size[r] += 1;
    }
    let mut label = vec![-1i32; n];
    let mut next = 0i32;
    let mut ids = vec![-1i32; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        if size[r] >= 2 {
            if label[r] < 0 {
                next += 1;
                label[r] = next;
            }
            ids[i] = label[r];
        }
    }
    ids
}

/// Halo-based refinement of a group catalogue: groups absorb nearby galaxies.
/// @description
/// Groups are visited from the most massive down. Group k has a centre galaxy, a projected
/// aperture `radius_mpc[k]` (comoving Mpc) and a line-of-sight aperture `los_mpc[k]` (comoving
/// Mpc, i.e. a velocity window already converted to distance). A galaxy whose projected distance
/// from the centre (at the centre's distance) is below the radius and whose line-of-sight
/// separation is below the window joins group k, unless it already belongs to a group of equal or
/// higher mass. Galaxies keep their old group otherwise.
/// @param ra_array Right ascension of every galaxy (degrees).
/// @param dec_array Declination of every galaxy (degrees).
/// @param comoving_distances Comoving distance of every galaxy (Mpc).
/// @param group_ids Group id per galaxy, -1 for none.
/// @param ids Ids of the groups that may absorb (one entry per group).
/// @param centre_idx 1-based index of each group's centre galaxy.
/// @param mass Mass of each group (any monotonic proxy; sets the order and ownership).
/// @param radius_mpc Projected aperture of each group (comoving Mpc).
/// @param los_mpc Line-of-sight aperture of each group (comoving Mpc).
/// @return New group id per galaxy.
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn absorb_into_groups(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    group_ids: Vec<i32>,
    ids: Vec<i32>,
    centre_idx: Vec<i32>,
    mass: Vec<f64>,
    radius_mpc: Vec<f64>,
    los_mpc: Vec<f64>,
) -> Vec<i32> {
    absorb_core(
        &ra_array,
        &dec_array,
        &comoving_distances,
        &group_ids,
        &ids,
        &centre_idx.iter().map(|&c| (c - 1) as usize).collect::<Vec<_>>(),
        &mass,
        &radius_mpc,
        &los_mpc,
    )
}

#[allow(clippy::too_many_arguments)]
fn absorb_core(
    ra: &[f64],
    dec: &[f64],
    dist: &[f64],
    group_ids: &[i32],
    ids: &[i32],
    centre: &[usize],
    mass: &[f64],
    radius: &[f64],
    los: &[f64],
) -> Vec<i32> {
    use fof::spherical_trig_funcs::convert_equitorial_to_cartesian;
    use kiddo::{ImmutableKdTree, SquaredEuclidean};
    use std::collections::HashMap;

    let n = ra.len();
    let units: Vec<[f64; 3]> = (0..n)
        .into_par_iter()
        .map(|i| convert_equitorial_to_cartesian(&ra[i], &dec[i]))
        .collect();
    let points: Vec<[f64; 3]> = (0..n)
        .map(|i| [units[i][0] * dist[i], units[i][1] * dist[i], units[i][2] * dist[i]])
        .collect();
    let tree = ImmutableKdTree::new_from_slice(&points);

    // mass of the group each galaxy currently belongs to (-inf for none)
    let gmass: HashMap<i32, f64> = ids.iter().copied().zip(mass.iter().copied()).collect();
    let mut owner_mass: Vec<f64> = group_ids
        .iter()
        .map(|g| *gmass.get(g).unwrap_or(&f64::NEG_INFINITY))
        .collect();
    let mut out = group_ids.to_vec();

    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by(|&a, &b| mass[b].partial_cmp(&mass[a]).unwrap().then(ids[a].cmp(&ids[b])));

    for k in order {
        let c = centre[k];
        let (r, l) = (radius[k], los[k]);
        // anything inside the cylinder is inside the ball of radius sqrt(r_max^2 + l^2), where
        // the projected separation at distance D_j is at most r (D_j / D_c) <= r (1 + l / D_c)
        let rmax = r * (1. + l / dist[c].max(1e-9));
        let ball = (rmax * rmax + l * l).sqrt();
        for nb in tree.within_unsorted::<SquaredEuclidean>(&points[c], ball * ball) {
            let j = nb.item as usize;
            if out[j] == ids[k] || owner_mass[j] >= mass[k] {
                continue;
            }
            if (dist[j] - dist[c]).abs() > l {
                continue;
            }
            let chord2: f64 = (0..3).map(|a| (units[j][a] - units[c][a]).powi(2)).sum();
            if chord2.sqrt() * dist[c] <= r {
                out[j] = ids[k];
                owner_mass[j] = mass[k];
            }
        }
    }
    out
}

/// Number of other galaxies in a redshift-space cylinder around every galaxy.
/// @description
/// The cylinder around galaxy i has projected radius `radius_mpc` (comoving Mpc, at the distance of
/// galaxy i) and half-length `los_mpc` (comoving Mpc) along the line of sight. Used for the local
/// density term of the linking lengths.
/// @param ra_array Right ascension of every galaxy (degrees).
/// @param dec_array Declination of every galaxy (degrees).
/// @param comoving_distances Comoving distance of every galaxy (Mpc).
/// @param radius_mpc Projected radius of the cylinder (comoving Mpc).
/// @param los_mpc Half-length of the cylinder along the line of sight (comoving Mpc).
/// @return Count of other galaxies inside the cylinder, per galaxy.
/// @export
#[extendr]
fn cylinder_counts(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    radius_mpc: f64,
    los_mpc: f64,
) -> Vec<i32> {
    cylinder_counts_core(&ra_array, &dec_array, &comoving_distances, radius_mpc, los_mpc)
}

fn cylinder_counts_core(ra: &[f64], dec: &[f64], dist: &[f64], r: f64, l: f64) -> Vec<i32> {
    use fof::spherical_trig_funcs::convert_equitorial_to_cartesian;
    use kiddo::{ImmutableKdTree, SquaredEuclidean};

    let n = ra.len();
    let units: Vec<[f64; 3]> = (0..n)
        .into_par_iter()
        .map(|i| convert_equitorial_to_cartesian(&ra[i], &dec[i]))
        .collect();
    let points: Vec<[f64; 3]> = (0..n)
        .map(|i| [units[i][0] * dist[i], units[i][1] * dist[i], units[i][2] * dist[i]])
        .collect();
    let tree = ImmutableKdTree::new_from_slice(&points);
    (0..n)
        .into_par_iter()
        .map(|i| {
            // as in absorb_core: the cylinder lies inside this ball
            let rmax = r * (1. + l / dist[i].max(1e-9));
            let ball2 = rmax * rmax + l * l;
            let mut c = 0;
            for nb in tree.within_unsorted::<SquaredEuclidean>(&points[i], ball2) {
                let j = nb.item as usize;
                if j == i || (dist[j] - dist[i]).abs() > l {
                    continue;
                }
                let chord2: f64 = (0..3).map(|a| (units[j][a] - units[i][a]).powi(2)).sum();
                if chord2.sqrt() * dist[i] <= r {
                    c += 1;
                }
            }
            c
        })
        .collect()
}

/// The original link finder of fof 0.1.16 (line-of-sight shell + angular tree), kept for
/// regression checks of `fof_links_fast`.
/// @param ra_array Array of right ascension values.
/// @param dec_array Array of declination values.
/// @param comoving_distances Array of comoving distances in Mpc.
/// @param linking_lengths_pos Angular linking length of every galaxy.
/// @param linking_lengths_los Line-of-sight linking length of every galaxy.
/// @return A list with the 1-based indices i and j of linked galaxies.
/// @export
#[extendr]
fn fof_links_legacy(
    ra_array: Vec<f64>,
    dec_array: Vec<f64>,
    comoving_distances: Vec<f64>,
    linking_lengths_pos: Vec<f64>,
    linking_lengths_los: Vec<f64>,
) -> List {
    let links = find_links(
        ra_array,
        dec_array,
        comoving_distances,
        linking_lengths_pos,
        linking_lengths_los,
    );
    let i_vec: Vec<usize> = links.iter().map(|(x, _)| *x + 1).collect();
    let j_vec: Vec<usize> = links.iter().map(|(_, y)| *y + 1).collect();
    list![i = i_vec, j = j_vec]
}

/// Creates a group catalog from the given arrays.
/// @description
/// This is the R wrapper for the rust functionality that builds the group catalog. There shouldn't
/// be a need to use this in R as a more R-friendly function should be available.
/// @param ra Array of right asscension values.
/// @param dec Array of declination values.
/// @param redshift Array of redshift values.
/// @param magnitudes Array of apparent magnitude values.
/// @param velocity_errors Array of velocity errors.
/// @param group_id Array of the group ids, where -1 represents galaxies not in a group.
/// @return A named list with group properties.
/// @export
#[extendr]
fn create_group_catalog(
    ra: Vec<f64>,
    dec: Vec<f64>,
    redshift: Vec<f64>,
    absolute_magnitudes: Vec<f64>,
    velocity_errors: Vec<f64>,
    group_ids: Vec<i32>,
    omega_m: f64,
    omega_k: f64,
    omega_l: f64,
    h0: f64,
) -> List {
    let catalog = GroupedGalaxyCatalog {
        ra,
        dec,
        redshift,
        absolute_magnitudes,
        velocity_errors,
        group_ids,
    };
    let cosmo = &Cosmology {
        omega_m,
        omega_k,
        omega_l,
        h0,
    };
    let group_catalog = catalog.calculate_group_properties(cosmo);
    list![
        group_id = group_catalog.ids,
        iter_ra = group_catalog.iter_ras,
        iter_dec = group_catalog.iter_decs,
        iter_redshift = group_catalog.iter_redshifts,
        iter_idx = group_catalog
            .iter_idxs
            .iter()
            .map(|id| id + 1)
            .collect::<Vec<usize>>(), // +1 idx for R
        median_redshift = group_catalog.median_redshifts,
        co_dist = group_catalog.distances,
        r50 = group_catalog.r50s,
        r100 = group_catalog.r100s,
        rsigma = group_catalog.rsigmas,
        multiplicity = group_catalog.multiplicity,
        velocity_dispersion_gap = group_catalog.velocity_dispersion_gap,
        velocity_dispersion_gap_err = group_catalog.velocity_dispersion_gap_err,
        mass_proxy = group_catalog.raw_masses,
        estimated_mass = group_catalog.estimated_masses,
        vd_corrected_mass = group_catalog.vd_corrected_masses,
        bcg_idxs = group_catalog
            .bcg_idxs
            .iter()
            .map(|id| id + 1)
            .collect::<Vec<usize>>(),
        bcg_ras = group_catalog.bcg_ras,
        bcg_decs = group_catalog.bcg_decs,
        bcg_redshifts = group_catalog.bcg_redshifts,
        center_of_light_ras = group_catalog.col_ras,
        center_of_light_decs = group_catalog.col_decs,
        total_absolute_mag = group_catalog.total_absolute_mags,
        flux_proxies = group_catalog.total_flux_proxies
    ]
}

/// Creates a pair catalog from the given arrays.
/// @description
/// This is the R wrapper for the rust functionality that builds the pair catalog. There shouldn't
/// be a need to use this in R as a more R-friendly function should be available.
/// @param ra Array of right asscension values.
/// @param dec Array of declination values.
/// @param redshift Array of redshift values.
/// @param magnitudes Array of apparent magnitude values.
/// @param group_id Array of the group ids, where -1 represents galaxies not in a group.
/// @return A named list with pair properties.
/// @export
#[extendr]
fn create_pair_catalog(
    ra: Vec<f64>,
    dec: Vec<f64>,
    redshift: Vec<f64>,
    absolute_magnitudes: Vec<f64>,
    group_ids: Vec<i32>,
) -> List {
    let catalog = GroupedGalaxyCatalog {
        ra,
        dec,
        redshift,
        absolute_magnitudes,
        velocity_errors: vec![50.; 1], // dummy variable
        group_ids,
    };

    let pair_catalog = catalog.calculate_pair_properties();
    list![
        pair_id = pair_catalog.ids,
        idx_1 = pair_catalog
            .idx_1
            .iter()
            .map(|id| id + 1)
            .collect::<Vec<i32>>(), // +1 for R
        idx_2 = pair_catalog
            .idx_2
            .iter()
            .map(|id| id + 1)
            .collect::<Vec<i32>>(),
        projected_separation = pair_catalog.projected_separation,
        velocity_separation = pair_catalog.velocity_separation,
        ra_bar = pair_catalog.ra_bar,
        dec_bar = pair_catalog.dec_bar,
        redshift_bar = pair_catalog.redshift_bar,
        total_absolute_mag = pair_catalog.total_absolute_mags,
    ]
}

/// Determines the s score as in Robotham+2011
/// @export
#[extendr]
fn calculate_s_score(measured_groups: &[i32], mock_groups: &[i32], min_group_size: usize) -> f64 {
    s_score(measured_groups, mock_groups, min_group_size)
}

/// The Harmoic Mean
/// @param values The array of objects of which to find the harmonic mean
/// @returns The harmonic mean.
/// @export
#[extendr]
fn calculate_harmonic_mean(values: Vec<f64>) -> f64 {
    harmonic_mean(values)
}

/// Completeness function to calculate the completeness at given positions.
/// @param ra_observed The Right Ascension of the galaxies that were observed, in degrees.
/// @param dec_observed The Declination of the galaxies in degrees that were observed, in degrees.
/// @param ra_target The Right Ascension of the galaxies that were targeted for observation in degrees.
/// @param dec_target The Declination of the galaxies that were targeted for observation in degress.
/// @param angular_radius The search area for each galaxy in degress.
/// @return An array of elements between 0-1.
/// @export
#[extendr]
fn calc_completeness_rust(
    ra_observed: Vec<f64>,
    dec_observed: Vec<f64>,
    ra_target: Vec<f64>,
    dec_target: Vec<f64>,
    angular_radius: Vec<f64>,
) -> Vec<f64> {
    let observed_catalog = PositionCatalog {
        ra_deg: ra_observed,
        dec_deg: dec_observed,
    };
    let target_catalog = PositionCatalog {
        ra_deg: ra_target,
        dec_deg: dec_target,
    };
    calculate_completeness(observed_catalog, target_catalog, angular_radius)
}

/// Overlap between found groups and true halos.
/// @description
/// For every found group (measured id != -1) finds the true halo that contributes most members,
/// and for every true halo finds the found group holding most of its members. Used for both the
/// member-level and population-level purity/completeness of a group catalogue against a mock.
/// @param measured_ids Found group id per galaxy, -1 for galaxies in no group.
/// @param true_ids True halo id per galaxy. Every galaxy must carry its own halo's id (no -1),
/// so that halos with members left as singletons are still counted.
/// @return A list with two tables. `group_*`: id, number of members, best halo, members from it.
/// `halo_*`: id, number of members in the catalogue, best group (-1 if all members are
/// singletons), members in it. Ties go to the lower id.
/// @export
#[extendr]
fn group_halo_overlap(measured_ids: &[i32], true_ids: &[i32]) -> List {
    use std::collections::HashMap;
    assert_eq!(measured_ids.len(), true_ids.len(), "id arrays must have the same length");

    let mut pair: HashMap<(i32, i32), i32> = HashMap::new();
    let mut gsize: HashMap<i32, i32> = HashMap::new();
    let mut hsize: HashMap<i32, i32> = HashMap::new();
    for (&g, &h) in measured_ids.iter().zip(true_ids.iter()) {
        *hsize.entry(h).or_insert(0) += 1;
        if g != -1 {
            *gsize.entry(g).or_insert(0) += 1;
            *pair.entry((g, h)).or_insert(0) += 1;
        }
    }

    let better = |c: i32, id: i32, best: &(i32, i32)| c > best.1 || (c == best.1 && id < best.0);
    let mut best_for_group: HashMap<i32, (i32, i32)> = HashMap::new();
    let mut best_for_halo: HashMap<i32, (i32, i32)> = HashMap::new();
    for (&(g, h), &c) in pair.iter() {
        let bg = best_for_group.entry(g).or_insert((h, 0));
        if better(c, h, bg) {
            *bg = (h, c);
        }
        let bh = best_for_halo.entry(h).or_insert((g, 0));
        if better(c, g, bh) {
            *bh = (g, c);
        }
    }

    let mut gids: Vec<i32> = gsize.keys().copied().collect();
    gids.sort_unstable();
    let mut hids: Vec<i32> = hsize.keys().copied().collect();
    hids.sort_unstable();

    let g_n: Vec<i32> = gids.iter().map(|g| gsize[g]).collect();
    let g_best: Vec<i32> = gids.iter().map(|g| best_for_group[g].0).collect();
    let g_nbest: Vec<i32> = gids.iter().map(|g| best_for_group[g].1).collect();
    let h_n: Vec<i32> = hids.iter().map(|h| hsize[h]).collect();
    let h_best: Vec<i32> = hids
        .iter()
        .map(|h| best_for_halo.get(h).map_or(-1, |b| b.0))
        .collect();
    let h_nbest: Vec<i32> = hids
        .iter()
        .map(|h| best_for_halo.get(h).map_or(0, |b| b.1))
        .collect();

    list![
        group_id = gids,
        group_n = g_n,
        group_best_halo = g_best,
        group_n_best = g_nbest,
        halo_id = hids,
        halo_n = h_n,
        halo_best_group = h_best,
        halo_n_best = h_nbest
    ]
}

// Macro to generate exports.
// This ensures exported functions are registered with R.
// See corresponding C code in `entrypoint.c`.
extendr_module! {
    mod Nessie;
    fn comoving_distances_at_z;
    fn z_at_comoving_distances;
    fn distance_modulus;
    fn h_at_z;
    fn calculate_max_rvirs;
    fn calculate_max_sigmas;
    fn fof_links_aaron;
    fn fof_links_fast;
    fn fof_links_legacy;
    fn fof_group_ids;
    fn absorb_into_groups;
    fn cylinder_counts;
    fn create_group_catalog;
    fn calculate_s_score;
    fn calculate_harmonic_mean;
    fn create_pair_catalog;
    fn calc_completeness_rust;
    fn gen_randoms;
    fn diff_covol;
    fn group_halo_overlap;
}

#[cfg(test)]
mod tests {
    use std::iter::zip;

    use super::*;

    #[test]
    fn test_components_from_links() {
        // 0-1-2 chain, 4-6 pair, 3 and 5 alone
        let ids = components_from_links(7, &[(1, 2), (0, 1), (4, 6)]);
        assert_eq!(ids, vec![1, 1, 1, -1, 2, -1, 2]);
        assert_eq!(components_from_links(3, &[]), vec![-1, -1, -1]);
    }

    #[test]
    fn test_absorb_core() {
        // big group 1 centred on galaxy 0, small group 2 (galaxies 3, 4), singleton 5 far away.
        let ra = vec![100.0, 100.01, 100.02, 100.05, 100.06, 120.0];
        let dec = vec![0.0; 6];
        let dist = vec![500.0, 500.5, 499.5, 500.2, 520.0, 500.0];
        let gid = vec![1, 1, -1, 2, 2, -1];
        // aperture: 0.5 Mpc (100.05 is 0.05 deg = 0.44 Mpc away at 500 Mpc), 5 Mpc in depth
        let out = absorb_core(&ra, &dec, &dist, &gid, &[1, 2], &[0, 3], &[1e14, 1e13],
                              &[0.5, 0.2], &[5.0, 2.0]);
        // 2 joins (close, singleton); 3 joins (close, smaller owner); 4 stays (20 Mpc deep);
        // 5 stays (far)
        assert_eq!(out, vec![1, 1, 1, 1, 2, -1]);
    }

    #[test]
    fn test_cylinder_counts() {
        // 0 and 1 close; 2 is 20 Mpc behind 0; 3 is far on the sky
        let ra = vec![100.0, 100.01, 100.0, 130.0];
        let dec = vec![0.0; 4];
        let dist = vec![500.0, 501.0, 520.0, 500.0];
        assert_eq!(cylinder_counts_core(&ra, &dec, &dist, 1.0, 5.0), vec![1, 1, 0, 0]);
        assert_eq!(cylinder_counts_core(&ra, &dec, &dist, 1.0, 25.0), vec![2, 2, 2, 0]);
    }

    #[test]
    fn test_cosdists_basic_lcdm() {
        let z = vec![0.3, 0.5, 0.1, 2.];
        let omega_m = 0.3;
        let omega_k = 0.0;
        let omega_l = 0.7;
        let h0 = 70.;
        let res = comoving_distances_at_z(z, omega_m, omega_k, omega_l, h0);
        let ans = vec![1194.39686972, 1888.62539593, 418.45448763, 5179.86207441];
        for (r, a) in zip(res, ans) {
            assert!((r - a).abs() < 1e-3)
        }
    }

    #[test]
    fn test_inverse_cosdist() {
        let redshifts = vec![0.3, 0.5, 0.1, 2.];
        let omega_m = 0.3;
        let omega_k = 0.0;
        let omega_l = 0.7;
        let h0 = 70.;
        let distances = comoving_distances_at_z(redshifts, omega_m, omega_k, omega_l, h0);
        let returned_z = z_at_comoving_distances(distances, omega_m, omega_k, omega_l, h0);
        let redshifts = vec![0.3, 0.5, 0.1, 2.];
        for (ret_z, z) in zip(returned_z, redshifts) {
            assert!((ret_z - z).abs() < 1e-5)
        }
    }
}
