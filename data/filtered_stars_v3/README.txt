EXPORT - the filtered stars of every cluster, for sharing   [CODE]
===================================================================
One CSV per cluster with every star that passed step 3's cuts (good measurement, right
distance, right motion, right colour-magnitude position, all measured against the orbit
where step 3 does that), plus where on the sky it sits relative to the cluster.

These are CANDIDATES, not certain members: inside the tidal radius almost all of them are
cluster stars, but further out most are ordinary field stars that happen to pass the same
cuts. Step 3's fitted background says how many such field stars to expect in each place
(column bg_density). Subtracting it is what reveals a tail or a halo.

Columns
  source_id, ra, dec, pmra, pmdec, pmra_error, pmdec_error, parallax, parallax_error,
  phot_g_mean_mag, bp_rp, ruwe, radial_velocity, radial_velocity_error   (Gaia DR3)
  x_deg, y_deg       offset from the cluster centre on the sky (x towards East, y North)
  r_deg, r_over_rt   distance from the centre, in degrees and in tidal radii
  pa_deg             position angle of the star seen from the centre (0 = North, 90 = East)
  zone               inside_rt | halo_ring (1-3 r_t) | tail_zone (3 r_t - test radius) | outer
  pm_expected_ra, pm_expected_dec, dist_expected_kpc
                     the orbit's motion and distance at the star's position (what step 3
                     compared the star with; equal to the cluster's own values when the
                     fixed cut was used)
  bg_density         expected field stars per square degree at this position (step 3's fit)

Also writes clusters.csv (one row per cluster: centre, distance, tidal radius, field radius,
orbit and Galactic-Centre directions, shape label, warning) and README.txt.

Made by tidal_study_v2/export_filtered_stars.py (github.com/Corp136/TidaleffectsOnGCs).
