#!/usr/bin/env Rscript
# =============================================================================
# Global forest-age adaptive modeling regions (RESOLVE 2017)
#
# Rules:
#   1. WWF BIOME 14 -> BIOME 1; keep 13 separate; exclude 98 and 99.
#   2. Retain ECO_ID with >= MIN_N eligible plot records.
#   3. Pool smaller adjacent ecoregions only within the SAME FINAL BIOME
#      and the SAME REALM until the pooled total reaches MIN_N.
#   4. Attach remaining weak/empty ECO_ID to adjacent supported groups.
#   5. Unsupported ECO_ID use a shared model for their final BIOME.
#   6. No continent-specific routing and no cross-BIOME training fallback.
#
# Training pool note: BIOME fallback uses ALL eligible samples from that
# final BIOME, including records assigned to successful local groups.
# SOURCE_ROW is a 1-based position in 01_Samples_with_REGION_ID.csv.
#
# The script does NOT train XGBoost and does NOT calculate AGE predictions.
# It overwrites output files with the SAME original output filenames.
# =============================================================================

suppressPackageStartupMessages({
  for (p in c("data.table", "sf")) {
    if (!requireNamespace(p, quietly = TRUE)) {
      stop("Required R package not installed: ", p,
           ". Run install.packages(c('data.table', 'sf'))", call. = FALSE)
    }
  }
  library(data.table)
  library(sf)
})

# 1. Configuration -------------------------------------------------------------
CONFIG <- list(
  sample_file = "C:/Users/h1878/Desktop/age_2020/fina_data/V5_01_FINAL_AGE_AGB_BIOME.csv",
  eco_file = "D:/plot_data/Fina_data/WWF_BOX/Ecoregions2017/Ecoregions2017.shp",
  out_dir = "C:/Users/h1878/Desktop/age_2020/fina_data/Ecoregions_plot",
  group_dir = "C:/Users/h1878/Desktop/age_2020/fina_data/Adaptive_Ecoregions_100",
  MIN_N = 200L,
  POINT_BATCH = 30000L,
  NEAR_GAP_M = 10000,
  MAX_NEAREST_KM = 50,
  WARN_NEAREST_KM = 5,
  EXPORT_GPKG = TRUE,
  DISSOLVE_REGIONS = TRUE,
  USE_MATCH_CACHE = FALSE,
  INVALID_AGE = c(999, 9999, 99999)
)

BIOME_NAMES <- c(
  "Tropical/subtropical moist broadleaf forests (including mangroves)",
  "Tropical/subtropical dry broadleaf forests",
  "Tropical/subtropical coniferous forests",
  "Temperate broadleaf and mixed forests",
  "Temperate coniferous forests",
  "Boreal forests / Taiga",
  "Tropical/subtropical grasslands, savannas and shrublands",
  "Temperate grasslands, savannas and shrublands",
  "Flooded grasslands and savannas",
  "Montane grasslands and shrublands",
  "Tundra",
  "Mediterranean forests, woodlands and scrub",
  "Deserts and xeric shrublands"
)

# 2. Basic helpers -------------------------------------------------------------
now <- function(...) cat(..., "\n", sep = "")
write_csv <- function(x, path) fwrite(x, path, bom = TRUE, na = "")

int_code <- function(x) {
  z <- suppressWarnings(as.numeric(as.character(x)))
  out <- rep(NA_integer_, length(z))
  ok <- is.finite(z) & z == trunc(z) & abs(z) < .Machine$integer.max
  out[ok] <- as.integer(z[ok])
  out
}

recode_biome <- function(x) {
  z <- int_code(x)
  z[z == 14L] <- 1L
  z[z %in% c(98L, 99L)] <- NA_integer_
  z[!is.na(z) & !z %in% 1:13] <- NA_integer_
  z
}

biome_key <- function(b) sprintf("BIOME_B%02d", as.integer(b))

assert_cols <- function(d, cols, context) {
  missing <- setdiff(cols, names(d))
  if (length(missing)) stop(context, " missing: ", paste(missing, collapse = ", "))
}

# 3. Read data -----------------------------------------------------------------
read_inputs <- function(cfg) {
  for (path in c(cfg$sample_file, cfg$eco_file)) {
    if (!file.exists(path)) stop("Input does not exist: ", path)
  }
  now("[1/8] Reading V5 samples...")
  p <- fread(cfg$sample_file, encoding = "UTF-8", showProgress = TRUE)
  nm <- trimws(gsub("\ufeff", "", names(p), fixed = TRUE))
  if (anyDuplicated(nm)) stop("Duplicate CSV column names")
  setnames(p, names(p), nm)
  assert_cols(p, c("Longitude", "Latitude", "AGE", "AGB"), "V5 samples")
  if (!nrow(p)) stop("Sample table is empty")
  
  input_biome <- rep(NA_integer_, nrow(p))
  input_field <- rep(NA_character_, nrow(p))
  for (field in intersect(c("BIOME", "New_BIOME_ID", "BIOME_Old"), names(p))) {
    b <- recode_biome(p[[field]])
    use <- is.na(input_biome) & !is.na(b)
    input_biome[use] <- b[use]
    input_field[use] <- field
  }
  p[, `:=`(
    SOURCE_ROW = seq_len(.N),
    Longitude = suppressWarnings(as.numeric(Longitude)),
    Latitude = suppressWarnings(as.numeric(Latitude)),
    AGE = suppressWarnings(as.numeric(AGE)),
    AGB = suppressWarnings(as.numeric(AGB)),
    INPUT_BIOME = input_biome,
    INPUT_BIOME_FIELD = input_field
  )]
  p[, COORD_VALID := is.finite(Longitude) & is.finite(Latitude) &
      Longitude >= -180 & Longitude <= 180 & Latitude >= -90 & Latitude <= 90]
  p[, AGE_VALID := is.finite(AGE) & AGE > 0 & !(AGE %in% cfg$INVALID_AGE)]
  p[, AGB_VALID := is.finite(AGB) & AGB >= 0]
  
  now("[2/8] Reading RESOLVE 2017 geometries...")
  e <- st_read(cfg$eco_file, quiet = TRUE)
  assert_cols(e, c("ECO_ID", "ECO_NAME", "BIOME_NUM", "REALM"), "Ecoregions2017")
  if (is.na(st_crs(e))) stop("Ecoregion shapefile has no CRS")
  e$ECO_ID <- int_code(e$ECO_ID)
  e$BIOME_NUM <- int_code(e$BIOME_NUM)
  e$BIOME_ID <- recode_biome(e$BIOME_NUM)
  e$REALM <- trimws(as.character(e$REALM))
  e$ECO_NAME <- as.character(e$ECO_NAME)
  e <- e[!is.na(e$ECO_ID) & e$ECO_ID > 0 & !st_is_empty(e), , drop = FALSE]
  sf_use_s2(TRUE)
  e <- st_transform(st_make_valid(e), 4326)
  e <- st_make_valid(e)
  e <- e[!st_is_empty(e), , drop = FALSE]
  bad_type <- !as.character(st_geometry_type(e)) %in% c("POLYGON", "MULTIPOLYGON")
  if (any(bad_type)) stop("Non-polygon geometry found in ecoregions; inspect ECO_ID: ",
                          paste(head(e$ECO_ID[bad_type], 15), collapse = ", "))
  
  excluded <- e[is.na(e$BIOME_ID) & e$BIOME_NUM %in% c(98L, 99L), , drop = FALSE]
  valid <- e[!is.na(e$BIOME_ID) & nzchar(e$REALM), , drop = FALSE]
  if (!nrow(valid)) stop("No valid ecological polygons after BIOME filtering")
  attr <- unique(as.data.table(st_drop_geometry(valid))[, .(
    ECO_ID, ECO_NAME, BIOME_NUM, REALM, BIOME_ID
  )])
  if (anyDuplicated(attr$ECO_ID)) {
    stop("Different attributes found for the same ECO_ID; resolve before modeling")
  }
  if (!length(unique(attr$BIOME_ID))) stop("No usable BIOME_ID")
  setorder(attr, ECO_ID)
  now("  Input records: ", nrow(p), "; Ecoregion features: ", nrow(valid),
      "; unique ECO_ID: ", nrow(attr), "; excluded 98/99 features: ", nrow(excluded))
  list(plots = p, eco = valid, excluded = excluded, attrs = attr)
}

# 4. Spatial matching ----------------------------------------------------------
match_points <- function(p, eco, excluded, cfg) {
  now("[3/8] Matching unique coordinates to ECO_ID...")
  unique_xy <- unique(p[COORD_VALID == TRUE, .(Longitude, Latitude)])
  setorder(unique_xy, Longitude, Latitude)
  unique_xy[, `:=`(ECO_ID = NA_integer_, ECO_MATCH_METHOD = "NOT_MATCHED",
                   ECO_MATCH_DISTANCE_KM = NA_real_)]
  cache <- file.path(cfg$out_dir, "00_ECO_Coordinate_Match_Cache.csv")
  used_cache <- FALSE
  if (isTRUE(cfg$USE_MATCH_CACHE) && file.exists(cache)) {
    old <- fread(cache)
    needed <- c("Longitude", "Latitude", "ECO_ID", "ECO_MATCH_METHOD", "ECO_MATCH_DISTANCE_KM")
    if (all(needed %in% names(old)) && !anyDuplicated(old, by=c("Longitude", "Latitude")) &&
        nrow(old) == nrow(unique_xy) &&
        identical(old$Longitude, unique_xy$Longitude) &&
        identical(old$Latitude, unique_xy$Latitude)) {
      unique_xy[, `:=`(ECO_ID = old$ECO_ID,
                       ECO_MATCH_METHOD = old$ECO_MATCH_METHOD,
                       ECO_MATCH_DISTANCE_KM = old$ECO_MATCH_DISTANCE_KM)]
      used_cache <- TRUE
      now("  WARNING: Reused coordinate cache; ensure ecoregions have NOT changed.")
    }
  }
  if (!used_cache) {
    total <- nrow(unique_xy)
    for (first in seq.int(1L, total, by = cfg$POINT_BATCH)) {
      ids <- first:min(total, first + cfg$POINT_BATCH - 1L)
      pts <- st_as_sf(unique_xy[ids, .(Longitude, Latitude)],
                      coords = c("Longitude", "Latitude"), crs = 4326)
      hits <- st_intersects(pts, eco, sparse = TRUE)
      chosen <- vapply(hits, function(x) {
        if (!length(x)) NA_integer_ else min(eco$ECO_ID[x])
      }, integer(1))
      method <- ifelse(lengths(hits) > 1, "POLYGON_MULTIPLE", "POLYGON")
      distance <- rep(0, length(ids))
      miss <- which(is.na(chosen))
      if (length(miss)) {
        # Never route a point in WWF 98/99 into a different BIOME.
        excluded_flag <- rep(FALSE, length(miss))
        if (nrow(excluded)) {
          excluded_flag <- lengths(st_intersects(pts[miss, ], excluded)) > 0L
        }
        if (any(excluded_flag)) {
          method[miss[excluded_flag]] <- "EXCLUDED_BIOME_98_99"
          distance[miss[excluded_flag]] <- NA_real_
        }
        remain <- miss[!excluded_flag]
        if (length(remain)) {
          close <- st_is_within_distance(pts[remain, ], eco,
                                         dist = cfg$MAX_NEAREST_KM * 1000)
          for (j in seq_along(remain)) {
            choices <- close[[j]]
            k <- remain[j]
            if (!length(choices)) {
              method[k] <- "NO_ECO_WITHIN_LIMIT"
              distance[k] <- NA_real_
              next
            }
            d <- as.numeric(st_distance(pts[k, ], eco[choices, , drop=FALSE]))
            ok <- which(is.finite(d))
            if (!length(ok)) next
            at <- ok[which.min(d[ok])]
            chosen[k] <- eco$ECO_ID[choices[at]]
            distance[k] <- d[at] / 1000
            method[k] <- "NEAREST"
          }
        }
      }
      unique_xy[ids, `:=`(ECO_ID = chosen, ECO_MATCH_METHOD = method,
                          ECO_MATCH_DISTANCE_KM = distance)]
      now("  Matched unique coordinates ", max(ids), "/", total)
    }
    write_csv(unique_xy, cache)
  }
  p[unique_xy, on = .(Longitude, Latitude), `:=`(
    ECO_ID = i.ECO_ID, ECO_MATCH_METHOD = i.ECO_MATCH_METHOD,
    ECO_MATCH_DISTANCE_KM = i.ECO_MATCH_DISTANCE_KM
  )]
  p[COORD_VALID == FALSE, `:=`(ECO_ID = NA_integer_,
                               ECO_MATCH_METHOD = "INVALID_COORD", ECO_MATCH_DISTANCE_KM = NA_real_)]
  invisible(p)
}

# 5. Ecological adjacency and adaptive grouping -------------------------------
build_groups <- function(eco, attrs, p, cfg) {
  now("[4/8] Building adjacency and adaptive groups...")
  nodes <- copy(attrs)
  counts <- p[COORD_VALID == TRUE & AGE_VALID == TRUE & AGB_VALID == TRUE &
                !is.na(ECO_ID), .(N_SAMPLES = .N,
                                  N_AGE100 = sum(AGE >= 100),
                                  N_AGE150 = sum(AGE >= 150)), by = ECO_ID]
  nodes[, `:=`(N_SAMPLES = 0L, N_AGE100 = 0L, N_AGE150 = 0L)]
  nodes[counts, on = "ECO_ID", `:=`(
    N_SAMPLES = i.N_SAMPLES, N_AGE100 = i.N_AGE100, N_AGE150 = i.N_AGE150
  )]
  if (sum(nodes$N_SAMPLES) == 0) stop("No eligible samples assigned to ECO_ID")
  
  # Each ECO_ID is a graph node, even if split into multiple polygon records.
  part_idx <- match(eco$ECO_ID, nodes$ECO_ID)
  nears <- st_is_within_distance(eco, eco, dist = cfg$NEAR_GAP_M)
  neighbors <- vector("list", nrow(nodes))
  for (i in seq_along(nears)) {
    from <- part_idx[i]
    candidates <- unique(part_idx[nears[[i]]])
    candidates <- candidates[!is.na(candidates) & candidates != from]
    neighbors[[from]] <- unique(c(neighbors[[from]], candidates))
  }
  for (i in seq_len(nrow(nodes))) {
    cand <- neighbors[[i]]
    neighbors[[i]] <- sort(cand[
      nodes$BIOME_ID[cand] == nodes$BIOME_ID[i] &
        nodes$REALM[cand] == nodes$REALM[i]
    ])
  }
  rm(nears)
  nodes[, `:=`(GROUP_ID = NA_character_, GROUP_METHOD = NA_character_)]
  strong <- which(nodes$N_SAMPLES >= cfg$MIN_N)
  if (length(strong)) {
    nodes[strong, `:=`(GROUP_ID = sprintf("ECO_%05d", ECO_ID),
                       GROUP_METHOD = "SINGLE_ECO")]
  }
  
  # Grow pools from low-count ECO_ID using only currently unassigned neighbors.
  # Weak connected components that cannot reach MIN_N are left for attachment
  # to existing supported groups; remaining ones will get BIOME fallback.
  failed <- rep(FALSE, nrow(nodes))
  while (any(is.na(nodes$GROUP_ID) & !failed & nodes$N_SAMPLES > 0L)) {
    candidates <- which(is.na(nodes$GROUP_ID) & !failed & nodes$N_SAMPLES > 0L)
    seed <- candidates[order(-nodes$N_SAMPLES[candidates], nodes$ECO_ID[candidates])[1L]]
    members <- seed
    examined <- seed
    total <- nodes$N_SAMPLES[seed]
    repeat {
      if (total >= cfg$MIN_N) break
      frontier <- setdiff(unique(unlist(neighbors[members], use.names=FALSE)), examined)
      frontier <- frontier[is.na(nodes$GROUP_ID[frontier])]
      if (!length(frontier)) break
      pick <- frontier[order(-nodes$N_SAMPLES[frontier], nodes$ECO_ID[frontier])[1L]]
      members <- c(members, pick)
      examined <- c(examined, pick)
      total <- total + nodes$N_SAMPLES[pick]
    }
    if (total >= cfg$MIN_N) {
      key <- sprintf("POOL_ECO_%05d", min(nodes$ECO_ID[members]))
      nodes[members, `:=`(GROUP_ID = key, GROUP_METHOD = "ADJACENT_POOL")]
    } else {
      failed[examined] <- TRUE
    }
  }
  
  # Attach unsupported ECO_ID (including empty ones) to an adjacent supported
  # group. The resulting spatial groups always contain a >= MIN_N core.
  for (pass in seq_len(nrow(nodes) + 1L)) {
    pending <- which(is.na(nodes$GROUP_ID))
    if (!length(pending)) break
    pending <- pending[order(-nodes$N_SAMPLES[pending], nodes$ECO_ID[pending])]
    n_attached <- 0L
    for (i in pending) {
      adjacent <- neighbors[[i]]
      adjacent <- adjacent[!is.na(nodes$GROUP_ID[adjacent])]
      if (!length(adjacent)) next
      # Deterministic: highest-count neighboring group, then lexical group ID.
      keys <- unique(nodes$GROUP_ID[adjacent])
      counts_by_key <- vapply(keys, function(k) sum(nodes$N_SAMPLES[
        !is.na(nodes$GROUP_ID) & nodes$GROUP_ID == k
      ]), numeric(1))
      chosen <- keys[order(-counts_by_key, keys)[1L]]
      nodes$GROUP_ID[i] <- chosen
      nodes$GROUP_METHOD[i] <- if (nodes$N_SAMPLES[i] == 0L) {
        "ATTACHED_EMPTY"
      } else {
        "ATTACHED_SMALL"
      }
      n_attached <- n_attached + 1L
    }
    if (n_attached == 0L) break
  }
  
  weak <- which(is.na(nodes$GROUP_ID))
  if (length(weak)) {
    nodes[weak, `:=`(GROUP_ID = sprintf("FALLBACK_ECO_%05d", ECO_ID),
                     GROUP_METHOD = "BIOME_FALLBACK")]
  }
  nodes[, GROUP_N := sum(N_SAMPLES), by = GROUP_ID]
  nodes[, GROUP_N_AGE150 := sum(N_AGE150), by = GROUP_ID]
  type <- nodes[, .(
    N_GROUP = sum(N_SAMPLES), N_ECO_ID = .N,
    BIOME_ID = BIOME_ID[1L], REALM = REALM[1L],
    N_BIOME = uniqueN(BIOME_ID), N_REALM = uniqueN(REALM),
    N_AGE100 = sum(N_AGE100), N_AGE150 = sum(N_AGE150),
    MEMBER_ECO_IDS = paste(ECO_ID, collapse=";"),
    MEMBER_ECO_NAMES = paste(ECO_NAME, collapse="; ")
  ), by = GROUP_ID]
  if (any(type$N_BIOME != 1L | type$N_REALM != 1L)) {
    stop("A spatial group crossed BIOME or REALM boundaries")
  }
  if (any(type[!grepl("^FALLBACK_", GROUP_ID), N_GROUP] < cfg$MIN_N)) {
    stop("A LOCAL/POOLED group has fewer than MIN_N samples")
  }
  nodes[, GROUP_TYPE := fifelse(startsWith(GROUP_ID, "ECO_"), "LOCAL",
                                fifelse(startsWith(GROUP_ID, "POOL_"), "POOLED", "BIOME"))]
  type[, GROUP_TYPE := fifelse(startsWith(GROUP_ID, "ECO_"), "LOCAL",
                               fifelse(startsWith(GROUP_ID, "POOL_"), "POOLED", "BIOME"))]
  setorder(nodes, ECO_ID)
  setorder(type, GROUP_ID)
  now("  Independent ECO groups: ", sum(type$GROUP_TYPE=="LOCAL"),
      "; pooled groups: ", sum(type$GROUP_TYPE=="POOLED"),
      "; fallback ECO_ID: ", sum(nodes$GROUP_TYPE=="BIOME"))
  list(nodes = nodes, groups = type)
}

# 6. Model registry and training index ----------------------------------------
make_models <- function(p, nodes, group_summary, cfg) {
  now("[5/8] Assigning REGION_ID and building shared BIOME training pools...")
  p[nodes, on="ECO_ID", `:=`(
    ECO_NAME = i.ECO_NAME,
    WWF_BIOME = i.BIOME_NUM,
    ECO_REALM = i.REALM,
    ECO_BIOME = i.BIOME_ID,
    SPATIAL_GROUP_ID = i.GROUP_ID,
    GROUP_METHOD = i.GROUP_METHOD,
    GROUP_VALID_N = i.GROUP_N
  )]
  p[, MODEL_BIOME := fifelse(COORD_VALID, ECO_BIOME, INPUT_BIOME)]
  p[, BIOME_CONFLICT := !is.na(INPUT_BIOME) & !is.na(ECO_BIOME) &
      INPUT_BIOME != ECO_BIOME]
  p[, TRAINING_ELIGIBLE := COORD_VALID & AGE_VALID & AGB_VALID &
      !is.na(ECO_ID) & !is.na(MODEL_BIOME)]
  p[, TRAINING_EXCLUSION_REASON := fcase(
    !COORD_VALID, "INVALID_COORD",
    !AGE_VALID, "INVALID_AGE",
    !AGB_VALID, "INVALID_AGB",
    ECO_MATCH_METHOD == "EXCLUDED_BIOME_98_99", "EXCLUDED_BIOME_98_99",
    is.na(ECO_ID), "NO_ECOREGION_MATCH",
    is.na(MODEL_BIOME), "NO_MODEL_BIOME",
    default = ""
  )]
  # MODEL_KEY is unique for each supported spatial group or shared BIOME.
  p[, MODEL_KEY := fifelse(!is.na(SPATIAL_GROUP_ID) &
                             !startsWith(SPATIAL_GROUP_ID, "FALLBACK_"),
                           paste0("LOCAL_", SPATIAL_GROUP_ID), biome_key(MODEL_BIOME))]
  p[, MODEL_LEVEL := fcase(
    startsWith(SPATIAL_GROUP_ID, "POOL_"), "POOLED",
    startsWith(SPATIAL_GROUP_ID, "ECO_"), "LOCAL",
    default = "BIOME")]
  p[is.na(MODEL_BIOME), `:=`(MODEL_KEY=NA_character_, MODEL_LEVEL=NA_character_)]
  
  nodes[, MODEL_KEY := fifelse(GROUP_TYPE %in% c("LOCAL", "POOLED"),
                               paste0("LOCAL_", GROUP_ID), biome_key(BIOME_ID))]
  nodes[, MODEL_LEVEL := GROUP_TYPE]
  registry <- unique(nodes[, .(MODEL_KEY, MODEL_LEVEL, BIOME_ID)])
  registry <- registry[!is.na(MODEL_KEY)]
  # The GeoPackage can only contain models that own ECO_ID geometry.
  # Rows with invalid coordinates may reference an existing BIOME fallback,
  # but must not create a geometry-less model in the registry.
  if (anyDuplicated(registry$MODEL_KEY)) {
    stop("MODEL_KEY has conflicting levels or BIOME assignments")
  }
  setorder(registry, MODEL_KEY)
  registry[, `:=`(REGION_ID = sprintf("REG_%03d", seq_len(.N)),
                  BIOME_NAME = BIOME_NAMES[BIOME_ID])]
  registry[, REGION_NAME := fifelse(MODEL_LEVEL == "BIOME",
                                    paste0("BIOME ", BIOME_ID, " - ", BIOME_NAME, " (shared)"),
                                    sub("^LOCAL_", "", MODEL_KEY))]
  # Retain human-readable ecological names for LOCAL and POOLED models.
  local_names <- nodes[GROUP_TYPE %in% c("LOCAL", "POOLED"), .(
    REGION_NAME = if (.N == 1L) ECO_NAME[1L] else
      paste0("Pooled: ", paste(head(unique(ECO_NAME), 2L), collapse=" / "),
             if (.N > 2L) paste0(" (+", .N-2L, " ecoregions)") else "")
  ), by=MODEL_KEY]
  registry[local_names, on="MODEL_KEY", REGION_NAME := i.REGION_NAME]
  registry[, `:=`(MODEL_TRAIN_N=0L, N_TRAIN_UNIQUE_COORD=0L, MODEL_READY=FALSE)]
  
  training <- p[TRAINING_ELIGIBLE == TRUE]
  sample_by_biome <- split(training$SOURCE_ROW, training$MODEL_BIOME)
  sample_by_group <- split(training$SOURCE_ROW, training$SPATIAL_GROUP_ID)
  idx_list <- vector("list", nrow(registry))
  for (j in seq_len(nrow(registry))) {
    if (registry$MODEL_LEVEL[j] == "BIOME") {
      use <- sample_by_biome[[as.character(registry$BIOME_ID[j])]]
    } else {
      key <- sub("^LOCAL_", "", registry$MODEL_KEY[j])
      use <- sample_by_group[[key]]
    }
    use <- sort(unique(use))
    if (!length(use)) use <- integer()
    registry$MODEL_TRAIN_N[j] <- length(use)
    registry$MODEL_READY[j] <- length(use) >= cfg$MIN_N
    if (length(use)) {
      registry$N_TRAIN_UNIQUE_COORD[j] <- uniqueN(paste(
        round(p$Longitude[use], 6), round(p$Latitude[use], 6)))
      idx_list[[j]] <- data.table(REGION_ID = registry$REGION_ID[j],
                                  SOURCE_ROW = use)
    }
  }
  training_index <- rbindlist(idx_list, use.names=TRUE, fill=TRUE)
  setorder(training_index, REGION_ID, SOURCE_ROW)
  p[registry, on="MODEL_KEY", `:=`(
    REGION_ID = i.REGION_ID,
    REGION_NAME = i.REGION_NAME,
    MODEL_TRAIN_N = i.MODEL_TRAIN_N
  )]
  nodes[registry, on="MODEL_KEY", `:=`(
    REGION_ID = i.REGION_ID, REGION_NAME = i.REGION_NAME,
    MODEL_TRAIN_N = i.MODEL_TRAIN_N,
    MODEL_READY = i.MODEL_READY
  )]
  group_summary[nodes[, .(GROUP_ID, MODEL_KEY, REGION_ID)][!duplicated(GROUP_ID)],
                on="GROUP_ID", `:=`(MODEL_KEY=i.MODEL_KEY, REGION_ID=i.REGION_ID)]
  
  registry[, `:=`(N_ASSIGNED_TOTAL=0L, N_ASSIGNED_VALID=0L,
                  N_ASSIGNED_AGE_VALID=0L, N_ECO_ID=0L, N_SPATIAL_GROUPS=0L)]
  assigned <- p[!is.na(REGION_ID), .(
    N_ASSIGNED_TOTAL=.N, N_ASSIGNED_VALID=sum(TRAINING_ELIGIBLE),
    N_ASSIGNED_AGE_VALID=sum(AGE_VALID)), by=REGION_ID]
  registry[assigned, on="REGION_ID", `:=`(
    N_ASSIGNED_TOTAL=i.N_ASSIGNED_TOTAL,
    N_ASSIGNED_VALID=i.N_ASSIGNED_VALID,
    N_ASSIGNED_AGE_VALID=i.N_ASSIGNED_AGE_VALID
  )]
  extent <- nodes[, .(N_ECO_ID=uniqueN(ECO_ID),
                      N_SPATIAL_GROUPS=uniqueN(GROUP_ID)), by=REGION_ID]
  registry[extent, on="REGION_ID", `:=`(
    N_ECO_ID=i.N_ECO_ID, N_SPATIAL_GROUPS=i.N_SPATIAL_GROUPS
  )]
  registry[, N_ASSIGNED_EXCLUDED := N_ASSIGNED_TOTAL - N_ASSIGNED_VALID]
  
  # Verify that each training-index record belongs to the expected BIOME.
  if (nrow(training_index)) {
    model_pos <- match(training_index$REGION_ID, registry$REGION_ID)
    sample_pos <- training_index$SOURCE_ROW
    stopifnot(!anyNA(model_pos), all(p$TRAINING_ELIGIBLE[sample_pos]),
              all(p$MODEL_BIOME[sample_pos] == registry$BIOME_ID[model_pos]),
              !anyDuplicated(training_index, by=c("REGION_ID", "SOURCE_ROW")))
  }
  if (anyNA(nodes$REGION_ID)) stop("An ECO_ID lacks a REGION_ID")
  if (sum(nodes$N_SAMPLES) != sum(p$TRAINING_ELIGIBLE)) {
    stop("Sample count mismatch between ECO nodes and training rows")
  }
  if (any(registry$MODEL_LEVEL != "BIOME" & !registry$MODEL_READY)) {
    stop("A LOCAL/POOLED model has fewer than MIN_N samples")
  }
  if (any(!registry$MODEL_READY)) {
    warning("Some shared BIOME models have insufficient samples. See 02 registry; ",
            "do not train those regions without additional data.", call.=FALSE)
  }
  list(plots=p, nodes=nodes, group_summary=group_summary,
       registry=registry, index=training_index)
}

# 7. GeoPackage export ---------------------------------------------------------
write_region_gpkg <- function(eco, nodes, registry, filename, dissolve=TRUE) {
  now("[7/8] Writing 07_RESOLVE_Model_Regions.gpkg...")
  sub <- copy(nodes[, .(ECO_ID, GROUP_ID, REGION_ID, REGION_NAME,
                        MODEL_KEY, MODEL_LEVEL, BIOME_ID, BIOME_NUM, REALM,
                        GROUP_N, MODEL_TRAIN_N, MODEL_READY)])
  pos <- match(eco$ECO_ID, sub$ECO_ID)
  if (anyNA(pos)) stop("Some ecoregion geometry has no model assignment")
  e <- eco
  for (nm in setdiff(names(sub), "ECO_ID")) e[[nm]] <- sub[[nm]][pos]
  tmp <- tempfile(pattern="resolve_regions_", tmpdir=dirname(filename), fileext=".gpkg")
  on.exit(if (file.exists(tmp)) unlink(tmp), add=TRUE)
  
  if (dissolve) {
    keys <- split(seq_len(nrow(e)), as.character(e$REGION_ID))
    ids <- names(keys)
    geom <- vector("list", length(keys))
    for (i in seq_along(keys)) {
      if (i <= 5 || i %% 20 == 0) now("  Dissolving ", i, "/", length(keys), " model regions...")
      g <- tryCatch(st_union(st_geometry(e[keys[[i]], , drop=FALSE])),
                    error=function(err) stop("Could not dissolve region ", ids[i], ": ",
                                             conditionMessage(err)))
      if (st_is_empty(g)) stop("Empty dissolved region: ", ids[i])
      geom[[i]] <- g[[1L]]
    }
    reg_pos <- match(ids, registry$REGION_ID)
    map <- st_sf(as.data.frame(registry[reg_pos]),
                 geometry=st_sfc(geom, crs=4326))
  } else {
    map <- e
  }
  if (any(st_is_empty(map))) stop("Empty geometry in exported model regions")
  st_write(map, tmp, layer="model_regions", quiet=TRUE)
  st_write(e, tmp, layer="source_ecoregions", quiet=TRUE, append=FALSE)
  check <- st_read(tmp, layer="model_regions", quiet=TRUE)
  if (dissolve && (!setequal(check$REGION_ID, registry$REGION_ID) ||
                   nrow(check) != nrow(registry))) {
    stop("GeoPackage model regions failed REGION_ID verification")
  }
  if (file.exists(filename)) {
    backup <- paste0(filename, ".previous")
    if (file.exists(backup)) unlink(backup)
    if (!file.rename(filename, backup)) stop("Cannot back up existing GeoPackage: ", filename)
    if (!file.rename(tmp, filename)) {
      file.rename(backup, filename)
      stop("Could not replace the old GeoPackage; previous file restored")
    }
    unlink(backup)
  } else if (!file.rename(tmp, filename)) {
    stop("Could not publish GeoPackage: ", filename)
  }
  now("  GPKG saved: ", filename, "; region features: ", nrow(check),
      "; source ecoregion features: ", nrow(e))
}

# 8. Main ----------------------------------------------------------------------
main <- function(cfg=CONFIG) {
  dir.create(cfg$out_dir, recursive=TRUE, showWarnings=FALSE)
  dir.create(cfg$group_dir, recursive=TRUE, showWarnings=FALSE)
  sf_use_s2(TRUE)
  input <- read_inputs(cfg)
  p <- input$plots
  match_points(p, input$eco, input$excluded, cfg)
  group <- build_groups(input$eco, input$attrs, p, cfg)
  result <- make_models(p, group$nodes, group$groups, cfg)
  p <- result$plots
  reg <- result$registry
  nodes <- result$nodes
  groups <- result$group_summary
  
  now("[6/8] Exporting model and sample tables...")
  write_csv(p, file.path(cfg$out_dir, "01_Samples_with_REGION_ID.csv"))
  write_csv(reg, file.path(cfg$out_dir, "02_Region_Model_Registry.csv"))
  write_csv(groups, file.path(cfg$out_dir, "03_Spatial_GROUP_ID_Decisions.csv"))
  write_csv(result$index, file.path(cfg$out_dir, "04_REGION_ID_Training_Index.csv"))
  write_csv(nodes, file.path(cfg$out_dir, "05_ECO_ID_to_REGION_ID.csv"))
  write_csv(p[TRAINING_ELIGIBLE == FALSE],
            file.path(cfg$out_dir, "06_Unmatched_or_Invalid_AGE.csv"))
  write_csv(p[ECO_MATCH_METHOD=="NEAREST", .(
    SOURCE_ROW, Longitude, Latitude, AGE, ECO_ID, REGION_ID,
    ECO_MATCH_DISTANCE_KM)],
    file.path(cfg$out_dir, "08_Nearest_Matched_Plots.csv"))
  write_csv(p[, .(N=.N, MAX_DISTANCE_KM=if (all(is.na(ECO_MATCH_DISTANCE_KM)))
    NA_real_ else max(ECO_MATCH_DISTANCE_KM, na.rm=TRUE)), by=ECO_MATCH_METHOD],
    file.path(cfg$out_dir, "09_Match_Method_Summary.csv"))
  write_csv(p[COORD_VALID==FALSE],
            file.path(cfg$out_dir, "10_Invalid_Coordinate_Plots.csv"))
  write_csv(reg, file.path(cfg$out_dir, "11_Region_Name_ID_Sample_Counts.csv"))
  biome_summary <- p[!is.na(MODEL_BIOME), .(
    N_TOTAL_ROWS=.N, N_VALID_AGE=sum(AGE_VALID),
    N_TRAINING_ELIGIBLE=sum(TRAINING_ELIGIBLE),
    N_AGE100=sum(TRAINING_ELIGIBLE & AGE >= 100),
    N_AGE150=sum(TRAINING_ELIGIBLE & AGE >= 150)), by=.(BIOME_ID=MODEL_BIOME)]
  all_biome <- data.table(BIOME_ID=1:13,
                          BIOME_NAME=BIOME_NAMES)
  biome_summary <- merge(all_biome, biome_summary, by="BIOME_ID", all.x=TRUE, sort=FALSE)
  for (name in c("N_TOTAL_ROWS", "N_VALID_AGE", "N_TRAINING_ELIGIBLE", "N_AGE100", "N_AGE150")) {
    set(biome_summary, which(is.na(biome_summary[[name]])), j=name, value=0L)
  }
  setorder(biome_summary, BIOME_ID)
  write_csv(biome_summary, file.path(cfg$out_dir, "12_BIOME_Sample_Summary.csv"))
  write_csv(p[BIOME_CONFLICT==TRUE],
            file.path(cfg$out_dir, "13_Input_Spatial_BIOME_Conflicts.csv"))
  
  # Additional compatible source-group outputs, automatically regenerated.
  group_nodes <- copy(nodes[, .(ECO_ID, ECO_NAME, GROUP_ID, BIOME_NUM, REALM,
                                BIOME_ID, GROUP_METHOD, N_SAMPLES, GROUP_N, MODEL_KEY, MODEL_LEVEL,
                                REGION_ID)])
  setnames(group_nodes, c("N_SAMPLES", "GROUP_N"), c("BUILD_ECO_N", "BUILD_GROUP_N"))
  write_csv(group_nodes, file.path(cfg$group_dir, "01_ECO_ID_to_GROUP_ID.csv"))
  write_csv(groups, file.path(cfg$group_dir, "02_GROUP_ID_Build_Summary.csv"))
  write_csv(data.table(
    KEY=c("ALGORITHM", "SAMPLE_FILE", "ECOREGION_FILE", "MIN_N", "NEAR_GAP_M", "BUILD_UTC"),
    VALUE=c("global_same_final_biome_same_realm_v2", cfg$sample_file, cfg$eco_file,
            as.character(cfg$MIN_N), as.character(cfg$NEAR_GAP_M),
            format(Sys.time(), tz="UTC", "%Y-%m-%d %H:%M:%S"))),
    file.path(cfg$group_dir, "03_Group_Build_Metadata.csv"))
  
  if (isTRUE(cfg$EXPORT_GPKG)) {
    write_region_gpkg(input$eco, nodes, reg,
                      file.path(cfg$out_dir, "07_RESOLVE_Model_Regions.gpkg"),
                      dissolve=isTRUE(cfg$DISSOLVE_REGIONS))
  }
  now("[8/8] Completed.")
  now("  Original sample records: ", nrow(p))
  now("  Eligible training records: ", sum(p$TRAINING_ELIGIBLE))
  now("  Model regions: ", nrow(reg),
      " | LOCAL=", sum(reg$MODEL_LEVEL=="LOCAL"),
      " POOLED=", sum(reg$MODEL_LEVEL=="POOLED"),
      " BIOME=", sum(reg$MODEL_LEVEL=="BIOME"))
  now("  Shared BIOME models below ", cfg$MIN_N, " samples: ",
      sum(!reg$MODEL_READY))
  now("  Output directory: ", cfg$out_dir)
  invisible(result)
}

# Optional map-only mode, using previously exported table 02 and 05.
# From a terminal: Sys.setenv(RESOLVE_MODE="map") before sourcing this script.
# This avoids repeating spatial sample matching if only GPKG export is needed.
run_map_only <- function(cfg=CONFIG) {
  node_file <- file.path(cfg$out_dir, "05_ECO_ID_to_REGION_ID.csv")
  reg_file <- file.path(cfg$out_dir, "02_Region_Model_Registry.csv")
  if (!file.exists(node_file) || !file.exists(reg_file)) {
    stop("Map-only mode requires existing tables 02 and 05")
  }
  nodes <- fread(node_file)
  reg <- fread(reg_file)
  eco <- st_read(cfg$eco_file, quiet=TRUE)
  assert_cols(eco, c("ECO_ID", "BIOME_NUM", "REALM"), "Ecoregions2017")
  eco$ECO_ID <- int_code(eco$ECO_ID)
  eco$BIOME_NUM <- int_code(eco$BIOME_NUM)
  eco$BIOME_ID <- recode_biome(eco$BIOME_NUM)
  eco <- eco[!is.na(eco$ECO_ID) & !is.na(eco$BIOME_ID) &
               !st_is_empty(eco), , drop=FALSE]
  sf_use_s2(TRUE)
  eco <- st_transform(st_make_valid(eco), 4326)
  write_region_gpkg(eco, nodes, reg,
                    file.path(cfg$out_dir, "07_RESOLVE_Model_Regions.gpkg"),
                    dissolve=isTRUE(cfg$DISSOLVE_REGIONS))
}

if (!isTRUE(getOption("resolve.skip_run", FALSE))) {
  mode <- tolower(Sys.getenv("RESOLVE_MODE", unset="full"))
  if (mode == "full") {
    result <- main(CONFIG)
  } else if (mode == "map") {
    run_map_only(CONFIG)
  } else {
    stop("RESOLVE_MODE must be 'full' or 'map'")
  }
}
