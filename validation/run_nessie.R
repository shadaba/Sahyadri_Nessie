# Run Nessie on a cut-sky region and score it against the true halos.
#
# Rscript run_nessie.R region=REGION.parquet out=OUTPREFIX b0=0.05,0.07 r0=18,30 [nu=0,0.3]
#         [nz=FULLSKY_NZ.csv] [zeval=0.2] [tables=0|1] [llclip=3]
#         [masscoef=COEF.json] [refine=fR,fv] [refine_minlogm=13] [refine_iter=1]
#         [dens=R,L] [eta=0]
#         [sample=parent|obs|nnz|hybrid] [comp=none|psel|ang:R] [weights=0|1] [attach=0|1]
#
# Fibre-collision incompleteness (region from make_collisions.py: OBS, P_SEL, Z_NN columns).
#   The TRUE halos and their richness always come from the parent (= target) catalogue, so
#   completeness is measured against what a complete survey would have.
#   sample=parent  all targets with redshifts (reference, ignores OBS)
#          obs     only the observed galaxies (OBS = 1) are grouped
#          nnz     every target is grouped; an unobserved one gets the redshift of its nearest
#                  observed neighbour on the sky (Z_NN)
#          hybrid  FoF runs on the observed galaxies only; afterwards the unobserved targets (with
#                  Z_NN) are added to the catalogue: they enter the group table (luminosity) and
#                  the refinement can absorb them; attach=1 also puts every unobserved target into
#                  the group of its nearest observed neighbour when that one is grouped; attach=2
#                  (group-aware) only when the target also lies within attach_r times the
#                  projected extent of that group (largest member distance from the group's
#                  centre, at least attach_min comoving Mpc/h): others stay ungrouped
#   comp   completeness c used in the linking lengths, b -> b c^(-1/3) (Nessie's convention):
#          psel = the input selection probability P_SEL of each galaxy; ang:R = observed/target
#          ratio within R comoving Mpc (projected) around each galaxy (Nessie's
#          calculate_completeness). The expectation of the density term is scaled by c too.
#   llunobs=f (sample=nnz): linking lengths of the unobserved targets (borrowed redshift) are
#          multiplied by f, so they link only to close neighbours (default 1)
#   zfill=COL (sample=nnz/hybrid): the redshift given to unobserved targets, Z_NN (default) or
#          Z_PZNN (photo-z-guided borrowing); llnomatch=f scales the linking lengths of those that
#          found no photo-z-consistent neighbour (PZ_MATCH = 0, redshift = photo-z)
#   h, om: cosmology (default Planck-like 0.6736, 0.3138); truth=auto|0: score against TRUE_GID /
#          HALO_MASS when present (mocks); without them only the group catalogue is written
#   weights=1 (sample=obs): group luminosity and richness are sums with w = 1/P_SEL, used in the
#          calibrated mass and in the richness selection (n_sel = round(sum w)).
#
# dens/eta: local-density term of the linking lengths. Every galaxy counts its neighbours in a
#   redshift-space cylinder of radius R and half-length L (comoving Mpc, cylinder_counts); with
#   the expectation E = rho(z) pi R^2 2L the linking lengths are multiplied by
#   ((count + 1) / (E + 1))^(-eta), clipped to [0.3, 1.5]. eta > 0 shortens them in dense regions.
#
# masscoef: E3 coefficients from mass_calib.py; the calibrated mass is then used for the group
#   selection in the population metrics (otherwise Nessie's estimated_mass).
# refine: after FoF, groups with log M >= refine_minlogm absorb galaxies within fR * R200b(M) in
#   projection and fv * sigma(M) along the line of sight (absorb_into_groups, most massive first).
#
# For every (b0, r0, nu) one row of metrics goes to OUTPREFIX_metrics.csv:
#  - Nessie / Robotham+2011 S_total for min group sizes 2 and 5
#  - population purity and completeness (see population_metrics) and their harmonic mean (fom_*)
# With tables=1 the per-group and per-halo match tables of every run are written as parquet.
#
# nz: full-sky n(z) table from make_nz.py. Without it the density comes from the region itself
# (which carries the region's large-scale structure).

suppressPackageStartupMessages({
  library(Nessie)
  library(arrow)
  library(data.table)
  library(jsonlite)
})

opt <- list(nu = "0", nz = "", zeval = "0.2", tables = "0", llclip = "3", masscoef = "",
            refine = "", refine_minlogm = "13", refine_iter = "1",
            dens = "", eta = "0", sample = "parent", comp = "none", weights = "0", attach = "0", llunobs = "1",
            attach_r = "1", attach_min = "0.3",
            zfill = "Z_NN", llnomatch = "1", h = "0.6736", om = "0.3138", truth = "auto")
for (a in commandArgs(trailingOnly = TRUE)) {
  kv <- strsplit(a, "=", fixed = TRUE)[[1]]
  opt[[kv[1]]] <- kv[2]
}
nums <- function(x) as.numeric(strsplit(x, ",")[[1]])
b0s <- nums(opt$b0); r0s <- nums(opt$r0); nus <- nums(opt$nu); clips <- nums(opt$llclip)
zeval_max <- as.numeric(opt$zeval)

H <- as.numeric(opt$h)      # R_MAG_ABS is M - 5 log10 h; masses in Msun/h
OM <- as.numeric(opt$om)
cosmo <- FlatCosmology$new(h = H, omega_matter = OM)

tab <- read_parquet(opt$region, as_data_frame = FALSE)
meta <- fromJSON(tab$metadata$region)
gal <- as.data.table(as.data.frame(tab))
rm(tab)
gal[, Z := as.numeric(Z)]
message(sprintf("%d galaxies, %.1f deg2", nrow(gal), meta$area_deg2))

gal[, ROW := .I - 1L]   # 0-based row in the region file
# truth (mocks): TRUE_GID and HALO_MASS; without them (real data) no scoring, only the catalogue
has_truth <- opt$truth != "0" && all(c("TRUE_GID", "HALO_MASS") %in% names(gal))
if (has_truth) {
  if (!"Z_COSMO" %in% names(gal)) gal[, Z_COSMO := Z]
  # true halos from the parent catalogue (n_par: members among all targets)
  halos <- gal[, .(M200B = HALO_MASS[1], z_halo = median(Z_COSMO), n_par = .N), by = TRUE_GID]
  setnames(halos, "TRUE_GID", "halo_id")
} else message("no truth columns: group catalogue only, no scoring")
if (opt$sample != "parent") {
  if (!"OBS" %in% names(gal)) stop("sample=", opt$sample, " needs OBS (make_collisions.py)")
  if (opt$sample == "obs") {
    gal <- gal[OBS == 1]
  } else {
    gal[OBS == 0, Z := as.numeric(get(opt$zfill))]
  }
  message(sprintf("sample=%s: %d galaxies, observed fraction %.3f", opt$sample, nrow(gal),
                  mean(gal$OBS)))
}
fsel <- if (opt$sample == "hybrid") gal$OBS == 1 else rep(TRUE, nrow(gal))   # FoF sample

# ---- mean density rho(z) [Mpc^-3] ----
if (nzchar(opt$nz)) {
  nz <- fread(opt$nz)
  chi_lo <- cosmo$comoving_distance(nz$z_lo)
  chi_hi <- cosmo$comoving_distance(nz$z_hi)
  rho_bin <- nz$n_gal / (nz$frac_area * 4 / 3 * pi * (chi_hi^3 - chi_lo^3))
  # smooth over about 40 Mpc (the default window of create_density_function)
  width <- max(1L, round(40 / median(chi_hi - chi_lo)))
  rho_s <- as.numeric(stats::filter(rho_bin, rep(1 / width, width), sides = 2))
  ok <- is.finite(rho_s) & rho_s > 0
  rho <- approxfun(0.5 * (nz$z_lo + nz$z_hi)[ok], rho_s[ok], rule = 2)
  message("density: full-sky n(z) from ", opt$nz, sprintf(" (smoothing %d bins)", width))
} else {
  rho <- create_density_function(gal$Z, total_counts = nrow(gal),
                                 survey_fractional_area = meta$frac_area, cosmology = cosmo)
  message("density: region n(z)")
}

cat_obj <- RedshiftCatalog$new(gal$RA, gal$DEC, gal$Z, rho, cosmo)
cat_obj$set_completeness()
cat_fof <- if (all(fsel)) cat_obj else
  RedshiftCatalog$new(gal$RA[fsel], gal$DEC[fsel], gal$Z[fsel], rho, cosmo)
compl <- rep(1, sum(fsel))
if (opt$comp == "psel") {
  compl <- pmax(as.numeric(gal$P_SEL[fsel]), 0.05)
} else if (startsWith(opt$comp, "ang:")) {
  rc <- as.numeric(sub("ang:", "", opt$comp))
  tgt <- as.data.table(as.data.frame(read_parquet(opt$region, col_select = c("RA", "DEC"))))
  rad <- rc / cosmo$comoving_distance(gal$Z[fsel]) * 180 / pi
  cat_fof$calculate_completeness(tgt$RA, tgt$DEC, rad)
  compl <- pmax(cat_fof$completeness, 0.05)
  rm(tgt)
}
cat_fof$set_completeness(compl)
if (opt$comp != "none") message(sprintf("completeness %s: median %.3f, 10%% %.3f", opt$comp,
                                        median(compl), quantile(compl, 0.1)))
wgal <- if (opt$weights == "1") pmin(1 / pmax(as.numeric(gal$P_SEL), 0.05), 20) else NULL

abs_mag <- gal$R_MAG_ABS + 5 * log10(H)   # M - 5 log h -> M for h = 0.6736

# true ids: every galaxy keeps its halo id for the overlap; halos with one member are -1 for S_total
if (has_truth) {
  true_gid <- as.integer(gal$TRUE_GID)
  halo_n_all <- tabulate(true_gid + 1L)
  cat_obj$mock_group_ids <- ifelse(halo_n_all[true_gid + 1L] >= 2L, true_gid, -1L)
}

# group catalogue without truth: observables of every group with >= 2 members
group_catalogue <- function(group_ids, gt, gmass) {
  g <- data.table(group_id = as.integer(gt$group_id), n = as.integer(gt$multiplicity),
                  z_grp = gt$median_redshift)
  merge(g, gmass, by = "group_id")
}


hmean <- function(a, b) ifelse(a + b > 0, 2 * a * b / (a + b), 0)

mass_coef <- if (nzchar(opt$masscoef)) unlist(fromJSON(opt$masscoef)$coef$E3) else NULL

# calibrated group mass (log10 Msun/h), design as E3 in mass_calib.py
calibrated_logmass <- function(gt) {
  L <- -0.4 * gt$total_absolute_mag - 10.5
  z <- pmax(gt$median_redshift, 0.005)
  n <- as.numeric(gt$multiplicity)
  has_sig <- as.numeric(gt$velocity_dispersion_gap > 0)
  mr <- ifelse(has_sig > 0, log10(pmax(gt$mass_proxy * H, 1e9)) - 13, 0)
  X <- cbind(1, L, L^2, z, z * L, z^2, mr, has_sig, 1 / sqrt(n), log10(n))
  as.numeric(X %*% mass_coef)
}

group_masses <- function(gt) {
  if (!is.null(wgal)) {   # weighted luminosity and richness (sample=obs, weights=1)
    ids <- cat_obj$group_ids
    ws <- data.table(g = ids, w = wgal, l = 10^(-0.4 * abs_mag))[g != -1, .(nw = sum(w), lw = sum(w * l)), by = g]
    m <- match(gt$group_id, ws$g)
    gt$total_absolute_mag <- -2.5 * log10(ws$lw[m])
    gt$multiplicity <- ws$nw[m]
  }
  data.table(n_sel = round(as.numeric(gt$multiplicity)),group_id = as.integer(gt$group_id),
             ra = gt$iter_ra, dec = gt$iter_dec, M_est = gt$estimated_mass * H,
             M_raw = gt$mass_proxy * H, M_vd = gt$vd_corrected_mass * H,
             r50 = gt$r50, r100 = gt$r100, rsigma = gt$rsigma,
             sigma_v = gt$velocity_dispersion_gap, tot_absmag = gt$total_absolute_mag,
             bcg_absmag = abs_mag[gt$bcg_idxs],
             M_sel = if (is.null(mass_coef)) gt$estimated_mass * H else 10^calibrated_logmass(gt))
}

# R200b (comoving Mpc) and sigma_los (km/s) for M in Msun/h; mean matter density in Msun / Mpc^3
rho_m <- 2.775e11 * OM * H^2
r200b_mpc <- function(m) (3 * (m / H) / (4 * pi * 200 * rho_m))^(1 / 3)
sigma_kms <- function(m, z) sqrt(4.301e-9 * (m / H) / (2 * r200b_mpc(m) / (1 + z)))

refine_groups <- function(group_ids, gt, gm, f_r, f_v, minlogm) {
  keep <- log10(gm$M_sel) >= minlogm
  if (!any(keep)) return(group_ids)
  z <- gt$median_redshift[keep]; m <- gm$M_sel[keep]
  los <- f_v * sigma_kms(m, z) * (1 + z) / cosmo$h0_grow(z)
  co <- cosmo$comoving_distance(gal$Z)
  new <- absorb_into_groups(gal$RA, gal$DEC, co, as.integer(group_ids), as.integer(gt$group_id[keep]),
                            as.integer(gt$iter_idx[keep]), m, f_r * r200b_mpc(m), los)
  size <- tabulate(new[new > 0])
  new[new > 0 & size[pmax(new, 1L)] < 2L] <- -1L
  new
}

# Population metrics.
#  completeness: of true halos with M200b >= Mcut and >= N members in the catalogue, the fraction
#    whose best group (most of its members) has this halo as its majority halo (rec); rec_bij also
#    needs that group to hold >= 50% of the halo's members.
#  purity: of found groups with >= N members and Nessie mass >= Mcut, the fraction whose majority
#    (>= 50%) halo has M200b >= Mcut / 10^0.5 (loose); the group mass is M_sel (calibrated mass
#    with masscoef, else Nessie's estimated_mass); uniq also needs the group to be that halo's
#    best group, so fragments of a split halo count as impure (one group per halo); bij further
#    needs the group to hold >= 50% of the halo's members.
#  compsel: rec, and the matched group also passes the group selection with tolerances: mass
#    M_sel >= Mcut / 10^0.5 and RICHNESS TOLERANCE: >= min(N, 3) members. A halo with >= 5 members
#    counts as recovered by a group of >= 3 members (agreed 2026-12-09, the richness analogue of
#    the 0.5 dex mass tolerance). compstrict keeps the old rule (group >= N members).
#  fom = harmonic mean(pur, comp); fomuniq = hm(puruniq, comp); fomsel = hm(puruniq, compsel);
#  fomstrict = hm(puruniq, compstrict);
#  fombij = hm(purbij, compbij).
population_metrics <- function(group_ids, gmass) {
  ov <- group_halo_overlap(as.integer(group_ids), true_gid)
  g <- data.table(group_id = ov$group_id, n = ov$group_n, best_halo = ov$group_best_halo,
                  n_best = ov$group_n_best)
  h <- data.table(halo_id = ov$halo_id, n = ov$halo_n, best_group = ov$halo_best_group,
                  n_best = ov$halo_n_best)
  h <- merge(halos, h, by = "halo_id", all.x = TRUE)   # halos with no galaxy in the sample too
  gz <- data.table(group_id = group_ids, Z = gal$Z)[group_id != -1, .(z_grp = median(Z)), by = group_id]
  g <- merge(g, gz, by = "group_id")
  g <- merge(g, gmass, by = "group_id", all.x = TRUE)
  g <- merge(g, halos[, .(best_halo = halo_id, M_best = M200B)], by = "best_halo")
  g <- merge(g, h[, .(best_halo = halo_id, halo_best_group = best_group, halo_n = n,
                      halo_n_best = n_best)], by = "best_halo")
  g[, loose := n_best / n >= 0.5]
  g[, uniq := loose & halo_best_group == group_id]
  g[, bij := uniq & halo_n_best / halo_n >= 0.5]
  h <- merge(h, g[, .(best_group = group_id, g_best_halo = best_halo, g_n = n_sel, g_n_best = n_best,
                      g_M_sel = M_sel, n_grp = n)], by = "best_group", all.x = TRUE)
  h[, rec := !is.na(g_best_halo) & g_best_halo == halo_id & g_n_best / n_grp >= 0.5]
  h[, rec_bij := rec & n_best / n >= 0.5]

  out <- list()
  for (nmin in c(2L, 3L, 5L)) {
    gs <- g[n_sel >= nmin & z_grp < zeval_max]
    for (lm in c(12.5, 13.0, 13.5)) {
      mcut <- 10^lm
      hs <- h[M200B >= mcut & n_par >= nmin & z_halo < zeval_max]   # parent richness
      gm <- gs[M_sel >= mcut]
      tag <- sprintf("N%d_M%.1f", nmin, lm)
      out[[paste0("ngrpM_", tag)]] <- nrow(gm)
      out[[paste0("nhalo_", tag)]] <- nrow(hs)
      out[[paste0("pur_", tag)]] <- pur <- mean(gm$loose & gm$M_best >= mcut / 10^0.5)
      out[[paste0("puruniq_", tag)]] <- puru <- mean(gm$uniq & gm$M_best >= mcut / 10^0.5)
      out[[paste0("purbij_", tag)]] <- purb <- mean(gm$bij & gm$M_best >= mcut / 10^0.5)
      out[[paste0("comp_", tag)]] <- comp <- mean(hs$rec)
      out[[paste0("compbij_", tag)]] <- compb <- mean(hs$rec_bij)
      gmin <- min(nmin, 3L)   # richness tolerance: a >= 3-member group recovers a >= 5-member halo
      out[[paste0("compstrict_", tag)]] <- mean(hs$rec & hs$g_n >= nmin &
                                                !is.na(hs$g_M_sel) & hs$g_M_sel >= mcut / 10^0.5)
      out[[paste0("compsel_", tag)]] <- comps <- mean(hs$rec & hs$g_n >= gmin &
                                                     !is.na(hs$g_M_sel) & hs$g_M_sel >= mcut / 10^0.5)
      out[[paste0("fomsel_", tag)]] <- hmean(puru, comps)
      ho <- hs[!is.na(n) & n >= nmin]   # halos that keep >= N members in the sample
      out[[paste0("nhaloobs_", tag)]] <- nrow(ho)
      out[[paste0("compselobs_", tag)]] <- mean(ho$rec & ho$g_n >= gmin & !is.na(ho$g_M_sel) &
                                                ho$g_M_sel >= mcut / 10^0.5)
      out[[paste0("fomstrict_", tag)]] <- hmean(puru, out[[paste0("compstrict_", tag)]])
      out[[paste0("fom_", tag)]] <- hmean(pur, comp)
      out[[paste0("fomuniq_", tag)]] <- hmean(puru, comp)
      out[[paste0("fombij_", tag)]] <- hmean(purb, compb)
    }
    out[[sprintf("ngrp_N%d", nmin)]] <- nrow(gs)
    out[[sprintf("purany_N%d", nmin)]] <- mean(gs$loose)
  }
  list(metrics = out, groups = g, halos = h)
}

# hybrid, attach=1: an unobserved target joins the group of its nearest observed neighbour
attach_to_nn <- function(ids) {   # NN_IDX: 0-based row of the nearest observed target
  iu <- which(!fsel)
  ids[iu] <- ids[as.integer(gal$NN_IDX[iu]) + 1L]
  ids
}

# hybrid, attach=2: as attach_to_nn, but only within the projected extent of the group
attach_limited <- function(ids, fac, rmin) {
  iu <- which(!fsel)
  nn <- as.integer(gal$NN_IDX[iu]) + 1L
  gid <- ids[nn]
  ux <- cos(gal$DEC * pi / 180) * cos(gal$RA * pi / 180)
  uy <- cos(gal$DEC * pi / 180) * sin(gal$RA * pi / 180)
  uz <- sin(gal$DEC * pi / 180)
  m <- data.table(g = ids[fsel & ids >= 0], x = ux[fsel & ids >= 0], y = uy[fsel & ids >= 0],
                  z = uz[fsel & ids >= 0], zz = gal$Z[fsel & ids >= 0])
  cen <- m[, .(cx = mean(x), cy = mean(y), cz = mean(z), zg = median(zz)), by = g]
  cen[, nrm := sqrt(cx^2 + cy^2 + cz^2)][, `:=`(cx = cx / nrm, cy = cy / nrm, cz = cz / nrm)]
  m <- cen[m, on = "g"]
  m[, ang := acos(pmin(1, x * cx + y * cy + z * cz))]
  ext <- m[, .(amax = max(ang)), by = g]
  cen <- ext[cen, on = "g"]
  cen[, alim := fac * pmax(amax, rmin / cosmo$comoving_distance(zg))]
  k <- match(gid, cen$g)
  ok <- !is.na(k) & gid >= 0
  a <- rep(Inf, length(iu))
  a[ok] <- acos(pmin(1, ux[iu[ok]] * cen$cx[k[ok]] + uy[iu[ok]] * cen$cy[k[ok]] + uz[iu[ok]] * cen$cz[k[ok]]))
  join <- ok & a <= cen$alim[pmax(k, 1L)]
  ids[iu[join]] <- gid[join]
  message(sprintf("attach=2: %d of %d unobserved targets join a group (%d have a grouped neighbour)",
                  sum(join), length(iu), sum(ok)))
  ids
}

rows <- list()
dens_ratio <- NULL
if (nzchar(opt$dens)) {
  dp <- nums(opt$dens)
  t0 <- Sys.time()
  zf <- gal$Z[fsel]
  cnt <- cylinder_counts(gal$RA[fsel], gal$DEC[fsel], cosmo$comoving_distance(zf), dp[1], dp[2])
  dens_ratio <- (cnt + 1) / (compl * rho(zf) * pi * dp[1]^2 * 2 * dp[2] + 1)
  message(sprintf("cylinder counts (R=%g, L=%g Mpc): %.1fs, median ratio %.2f", dp[1], dp[2],
                  as.numeric(Sys.time() - t0, units = "secs"), median(dens_ratio)))
}
etas <- nums(opt$eta)

for (clip in clips) for (nu in nus) for (eta in etas) {
  ll_scale <- if (nu == 0) NULL else luminosity_ll_scale(abs_mag[fsel], gal$Z[fsel], nu, max_scale = clip)
  if (eta != 0) {
    if (is.null(dens_ratio)) stop("eta needs dens=R,L")
    fd <- pmin(pmax(dens_ratio^(-eta), 0.3), 1.5)
    ll_scale <- if (is.null(ll_scale)) fd else ll_scale * fd
  }
  if ((opt$llunobs != "1" || opt$llnomatch != "1") && opt$sample == "nnz") {
    fu <- ifelse(gal$OBS == 1, 1, as.numeric(opt$llunobs))
    if (opt$llnomatch != "1") fu[gal$OBS == 0 & gal$PZ_MATCH == 0] <- as.numeric(opt$llnomatch)
    ll_scale <- if (is.null(ll_scale)) fu else ll_scale * fu
  }
  for (b0 in b0s) for (r0 in r0s) {
    t0 <- Sys.time()
    cat_fof$run_fof(b0 = b0, r0 = r0, ll_scale = ll_scale)
    if (!all(fsel)) {   # hybrid: map onto all targets, unobserved ones start ungrouped
      ids <- rep(-1L, nrow(gal)); ids[fsel] <- cat_fof$group_ids
      if (opt$attach == "1") ids <- attach_to_nn(ids)
      if (opt$attach == "2") ids <- attach_limited(ids, as.numeric(opt$attach_r), as.numeric(opt$attach_min))
      cat_obj$group_ids <- ids
    }
    t_fof <- as.numeric(Sys.time() - t0, units = "secs")
    s2 <- s5 <- NA
    if (has_truth) {
      s2 <- cat_obj$compare_to_mock(min_group_size = 2)
      s5 <- cat_obj$compare_to_mock(min_group_size = 5)
    }
    t1 <- Sys.time()
    gt <- cat_obj$calculate_group_table(abs_mag, rep(0, nrow(gal)))
    t_gt <- as.numeric(Sys.time() - t1, units = "secs")
    gmass <- group_masses(gt)
    if (nzchar(opt$refine)) {
      fr <- nums(opt$refine)
      for (it in seq_len(as.integer(opt$refine_iter))) {   # re-estimate masses, absorb again
        cat_obj$group_ids <- refine_groups(cat_obj$group_ids, gt, gmass, fr[1], fr[2],
                                           as.numeric(opt$refine_minlogm))
        gt <- cat_obj$calculate_group_table(abs_mag, rep(0, nrow(gal)))
        gmass <- group_masses(gt)
      }
      if (has_truth) {
        s2 <- cat_obj$compare_to_mock(min_group_size = 2)
        s5 <- cat_obj$compare_to_mock(min_group_size = 5)
      }
    }
    pm <- if (has_truth) population_metrics(cat_obj$group_ids, gmass) else
      list(metrics = list(ngrp_N2 = nrow(gt), ngrp_N5 = sum(gt$multiplicity >= 5)),
           groups = group_catalogue(cat_obj$group_ids, gt, gmass))
    t_pm <- as.numeric(Sys.time() - t1, units = "secs") - t_gt
    row <- c(list(b0 = b0, r0 = r0, nu = nu, llclip = clip, eta = eta,
                  dens = if (nzchar(opt$dens)) opt$dens else "none",
                  mass = if (is.null(mass_coef)) "nessie" else "cal",
                  refine = if (nzchar(opt$refine)) paste(opt$refine, opt$refine_minlogm, opt$refine_iter) else "none",
                  t_fof = t_fof, t_grouptable = t_gt, t_metrics = t_pm,
                  S_tot_N2 = s2, S_tot_N5 = s5), pm$metrics)
    if (has_truth) message(sprintf(paste("b0=%.3f r0=%.1f nu=%.2f clip=%g  fof %.1fs table %.1fs metrics %.1fs  S2=%.3f S5=%.3f",
                          " N5,M13: puruniq=%.3f comp=%.3f compsel=%.3f fomsel=%.3f fombij=%.3f"),
                    b0, r0, nu, clip, t_fof, t_gt, t_pm, s2, s5, row$puruniq_N5_M13.0, row$comp_N5_M13.0,
                    row$compsel_N5_M13.0, row$fomsel_N5_M13.0, row$fombij_N5_M13.0)) else
      message(sprintf("b0=%.3f r0=%.1f nu=%.2f  fof %.1fs table %.1fs: %d groups (N>=2), %d with N>=5",
                      b0, r0, nu, t_fof, t_gt, nrow(gt), sum(gt$multiplicity >= 5)))
    rows[[length(rows) + 1]] <- as.data.table(row)
    fwrite(rbindlist(rows), paste0(opt$out, "_metrics.csv"))
    if (opt$tables == "1") {
      tag <- paste0(sprintf("b%.3f_r%.1f_nu%.2f", b0, r0, nu), if (eta != 0) sprintf("_eta%.2f", eta) else "")
      write_parquet(pm$groups, sprintf("%s_grouptable_%s.parquet", opt$out, tag))
      if (has_truth) write_parquet(pm$halos, sprintf("%s_halotable_%s.parquet", opt$out, tag))
      ll <- cat_fof$linking_lengths(b0, r0, ll_scale = ll_scale)
      full <- function(x) { y <- rep(NA_real_, nrow(gal)); y[fsel] <- x; y }   # NA: not in the FoF
      write_parquet(data.frame(group_id = cat_obj$group_ids, row_idx = gal$ROW, z_used = gal$Z,
                               ll_pos_mpc = full(ll$pos * ll$comoving_distances), ll_los_mpc = full(ll$los),
                               ll_scale = full(if (is.null(ll_scale)) 1 else ll_scale)),
                    sprintf("%s_groups_%s.parquet", opt$out, tag))
    }
  }
}
