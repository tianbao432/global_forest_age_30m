# ============================================================
# Global 2020 forest-age modeling-region map with large, high-contrast labels
# One high-resolution PNG; each original REGION_ID is preserved.
# Labels: BIOME_ID / REGION_ID without REG_ (e.g. 7/037).
# Equal Earth with a two-row biome key, no axes, graticules or Antarctic area.
# Thirteen HCL color families, with local contrast for neighboring regions.
# All visible regions keep their labels; no polygons discarded by area.
# Compatible with current R 07_RESOLVE_Model_Regions.gpkg:
#   model_regions: BIOME_ID, REGION_ID, REGION_NAME, MODEL_KEY, MODEL_LEVEL
#   source_ecoregions: original ECO_ID boundaries (optional)
# WWF 14 -> BIOME_ID 1; retain WWF 13; exclude 98/99 when deriving BIOME_ID.
# ============================================================

# 1. Configuration --------------------------------------------

config <- list(
  input_gpkg = paste0(
    "C:/Users/h1878/Desktop/age_2020/fina_data/",
    "Ecoregions_plot/07_RESOLVE_Model_Regions.gpkg"
  ),
  layer_name = "model_regions",
  source_layer_name = "source_ecoregions",
  output_folder = "Region_Map_Single_PNG",
  output_file = "01_Global_Model_Regions_Legend.png",
  map_crs = "+proj=eqearth +lon_0=0 +datum=WGS84 +units=m +no_defs",
  antarctica_cutoff_lat = -60,
  
  # The map keeps its original dimensions. The key gets its own strip below.
  width_in = 22,
  height_in = 9.5,
  legend_height_in = 1.05,
  dpi = 600,
  
  # All region IDs use the same ggplot2 size in millimeters.
  font_family = "sans",
  label_face = "bold",
  label_size = 6.0,
  label_padding = 0.085,
  label_box_padding = 0.15,
  label_point_padding = 0.075,
  label_border_size = 0.065,
  label_force = 3.8,
  label_force_pull = 0.45,
  label_max_time = 120,
  label_max_iter = 300000L,
  label_inset = 0.014,
  
  # Label colors
  label_fill = "#FFFFFF",
  label_fill_alpha = 0.94,
  label_text_color = "#101820",
  
  # Leader lines
  segment_color = "#536C72",
  segment_linewidth = 0.34,
  segment_alpha = 0.80,
  
  # Fine underlying ecoregions, clearer model boundaries, biome outlines.
  draw_source_boundaries = TRUE,
  source_linewidth = 0.034,
  source_linealpha = 0.28,
  region_linewidth = 0.14,
  region_linealpha = 0.55,
  biome_linewidth = 0.35,
  biome_linealpha = 0.85,
  frame_linewidth = 0.16,
  source_color = "#FFFFFF",
  region_color = "#536C72",
  biome_color = "#2C454B",
  frame_color = "#C9D4D7",
  
  # Low-saturation ocean/land and coherent color families by biome.
  ocean_color = "#F5F8FA",
  land_color = "#EEECE6",
  # The position of each hue is its final BIOME_ID (1 through 13).
  family_hue = c(145, 96, 171, 119, 208, 238, 76,
                 51, 188, 296, 264, 349, 27),
  hue_offset = c(0, -5, 5, -10, 10),
  luminance = c(72, 81, 62, 77, 67, 86),
  chroma = c(32, 41, 23),
  
  # The number in each swatch matches the first part of the map label.
  # This list uses the final BIOME_ID codes, including WWF 14 in group 1.
  biome_names = c(
    "Tropical moist forest", "Tropical dry forest", "Tropical conifer forest",
    "Temperate broadleaf/mixed", "Temperate conifer forest", "Boreal forest",
    "Tropical savanna", "Temperate grassland", "Flooded grassland",
    "Montane grassland", "Tundra", "Mediterranean forest",
    "Desert/xeric shrubland"
  ),
  legend_size = 6.0,
  legend_text_color = "#000000",
  legend_key_width_mm = 10.4,
  legend_key_height_mm = 7.6,
  legend_name_gap_mm = 2.0,
  legend_item_gap_mm = 7.5,
  legend_margin_mm = 8.0,
  seed = 20261201L
)

# 2. Packages -------------------------------------------------

packages <- c(
  "sf", "dplyr", "ggplot2", "ggrepel", "rnaturalearthdata", "ragg"
)
missing_packages <- packages[
  !vapply(packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages)) {
  install.packages(missing_packages, repos = "https://cloud.r-project.org")
}
if (!all(vapply(packages, requireNamespace, logical(1), quietly = TRUE))) {
  stop("Some required packages could not be installed.", call. = FALSE)
}
suppressPackageStartupMessages({
  library(sf)
  library(dplyr)
  library(ggplot2)
})

# 3. Geometry helpers -----------------------------------------

assert_ids <- function(expected, observed, stage) {
  if (!setequal(expected, observed)) {
    stop(
      stage, " failed. Missing IDs: ",
      paste(setdiff(expected, observed), collapse = ", "),
      "; unexpected IDs: ",
      paste(setdiff(observed, expected), collapse = ", "),
      call. = FALSE
    )
  }
}

polygon_only <- function(x) {
  x <- sf::st_make_valid(x)
  if (any(sf::st_geometry_type(x) == "GEOMETRYCOLLECTION")) {
    x <- suppressWarnings(sf::st_collection_extract(x, "POLYGON"))
  }
  keep <- sf::st_geometry_type(x) %in% c("POLYGON", "MULTIPOLYGON") &
    !sf::st_is_empty(x)
  x[keep, , drop = FALSE]
}

project_polygons <- function(x, target_crs) {
  x <- polygon_only(x)
  x <- sf::st_transform(x, 4326)
  x <- sf::st_wrap_dateline(
    x, options = c("WRAPDATELINE=YES", "DATELINEOFFSET=10"),
    quiet = TRUE
  )
  polygon_only(sf::st_transform(x, target_crs))
}

make_world_frame <- function(target_crs, cutoff_lat) {
  # Unlike the earlier code, the FRAME ITSELF starts at -60 latitude.
  # That removes the empty Antarctic region instead of retaining a full
  # -90..90 canvas after clipping only the geographic layers.
  if (!is.finite(cutoff_lat) || cutoff_lat < -85 || cutoff_lat >= 0) {
    stop("Invalid Antarctic cutoff latitude.")
  }
  lon <- seq(-180, 180, by = 1)
  lat <- seq(cutoff_lat, 90, length.out = 181)
  edge <- rbind(
    cbind(lon, rep(cutoff_lat, length(lon))),
    cbind(rep(180, length(lat)), lat),
    cbind(rev(lon), rep(90, length(lon))),
    cbind(rep(-180, length(lat)), rev(lat))
  )
  edge <- rbind(edge, edge[1, ])
  frame <- sf::st_sfc(sf::st_polygon(list(edge)), crs = 4326)
  sf::st_sf(geometry = sf::st_transform(frame, target_crs))
}

make_display_mask <- function(frame, cutoff_lat) {
  # Equal Earth parallels are horizontal in projected coordinates.
  cutoff_point <- sf::st_sfc(
    sf::st_point(c(0, cutoff_lat)), crs = 4326
  )
  cutoff_point <- sf::st_transform(cutoff_point, sf::st_crs(frame))
  cutoff_y <- as.numeric(sf::st_coordinates(cutoff_point)[1, 2])
  
  b <- sf::st_bbox(frame)
  b["xmin"] <- b["xmin"] - 1
  b["xmax"] <- b["xmax"] + 1
  b["ymax"] <- b["ymax"] + 1
  b["ymin"] <- cutoff_y
  sf::st_as_sfc(b)
}

clip_display_geometry <- function(x, display_mask) {
  clipped <- suppressWarnings(
    sf::st_intersection(x, display_mask)
  )
  polygon_only(clipped)
}

map_limits <- function(x, padding = 0.04) {
  b <- sf::st_bbox(x)
  dx <- max(as.numeric(b["xmax"] - b["xmin"]) * padding, 100000)
  dy <- max(as.numeric(b["ymax"] - b["ymin"]) * padding, 100000)
  list(
    x = as.numeric(b[c("xmin", "xmax")]) + c(-dx, dx),
    y = as.numeric(b[c("ymin", "ymax")]) + c(-dy, dy)
  )
}

# Resolve the final BIOME code from current and legacy R exports.
# Important: the CURRENT model_regions layer uses BIOME_ID (1:13), NOT BIOME12_ID.
# Do not remap WWF 13 to 7: it is a separate BIOME in the current workflow.
standardize_biome <- function(raw) {
  nms <- names(raw)
  candidates <- c("BIOME_ID", "BIOME12_ID", "ECO_BIOME", "BIOME_NUM")
  present <- candidates[candidates %in% nms]
  if (!length(present)) {
    stop(
      "No biome ID field found in model_regions. Available fields: ",
      paste(nms, collapse = ", "),
      ". Expected BIOME_ID (preferred), BIOME12_ID or BIOME_NUM.",
      call. = FALSE
    )
  }
  # Prefer R-exported final BIOME_ID, only fall back to older fields if absent.
  field <- present[1L]
  values <- suppressWarnings(as.numeric(as.character(raw[[field]])))
  if (any(!is.finite(values)) || any(values != trunc(values))) {
    stop("Noninteger/NA values in biome field: ", field, call. = FALSE)
  }
  values <- as.integer(values)
  if (field == "BIOME_NUM") {
    values[values == 14L] <- 1L
    if (any(values %in% c(98L, 99L))) {
      stop("The input model_regions still contains excluded BIOME 98/99.",
           call. = FALSE)
    }
  }
  if (any(!values %in% 1:13)) {
    stop("Invalid BIOME values in ", field, ": ",
         paste(sort(unique(values[!values %in% 1:13])), collapse = ", "),
         ". Expected 1:13 with WWF 14 -> 1.", call. = FALSE)
  }
  raw$BIOME_ID <- values
  message("Using biome field: ", field,
          " | final BIOME_ID values: ",
          paste(sort(unique(values)), collapse = ", "))
  raw
}

make_label_data <- function(regions) {
  parts <- suppressWarnings(
    sf::st_cast(regions[, c("REGION_ID", "BIOME_ID")], "POLYGON")
  )
  parts$PART_AREA <- as.numeric(sf::st_area(parts))
  largest <- parts %>%
    group_by(REGION_ID) %>%
    slice_max(PART_AREA, n = 1, with_ties = FALSE) %>%
    ungroup()
  points <- suppressWarnings(sf::st_point_on_surface(largest))
  xy <- sf::st_coordinates(points)
  data.frame(
    REGION_ID = as.character(points$REGION_ID),
    BIOME_ID = points$BIOME_ID,
    X = xy[, 1], Y = xy[, 2],
    LABEL = paste0(points$BIOME_ID, "/", sub("^REG_", "", points$REGION_ID)),
    stringsAsFactors = FALSE
  )
}

make_label_limits <- function(frame, inset) {
  b <- sf::st_bbox(frame)
  width <- as.numeric(b["xmax"] - b["xmin"])
  height <- as.numeric(b["ymax"] - b["ymin"])
  list(
    x = as.numeric(b[c("xmin", "xmax")]) + c(1, -1) * width * inset,
    y = as.numeric(b[c("ymin", "ymax")]) + c(1, -1) * height * inset
  )
}

# 4. Harmonized biome-family colors with neighbor contrast ---------

make_biome_palettes <- function(config) {
  stopifnot(length(config$family_hue) == 13L)
  grid <- expand.grid(h = config$hue_offset, l = config$luminance,
                      c = config$chroma)
  lapply(config$family_hue, function(hue) {
    unique(grDevices::hcl(
      h = (hue + grid$h) %% 360, c = grid$c, l = grid$l, fixup = TRUE
    ))
  })
}

assign_region_colors <- function(ids, biome_id, touching, family) {
  # Prioritize perceptual separation between neighbors. Each REGION_ID
  # receives one distinct color from the corresponding biome palette.
  n <- length(ids)
  if (!n || length(biome_id) != n || length(touching) != n ||
      anyDuplicated(ids) || any(!biome_id %in% 1:13)) {
    stop("Region palette requires one REGION_ID per row and BIOME_ID 1..13.")
  }
  
  all_colors <- unique(unlist(family, use.names = FALSE))
  family_idx <- lapply(family, function(p) match(p, all_colors))
  rgb <- t(grDevices::col2rgb(all_colors)) / 255
  lab <- grDevices::convertColor(rgb, from = "sRGB", to = "Lab")
  
  nearest_lab <- function(possible, reference) {
    if (!length(reference)) return(rep(0, length(possible)))
    a <- lab[possible, , drop = FALSE]
    b <- lab[reference, , drop = FALSE]
    vapply(seq_len(nrow(a)), function(k) {
      min(sqrt(rowSums((b - matrix(a[k, ], nrow(b), 3,
                                   byrow = TRUE))^2)))
    }, numeric(1))
  }
  
  touching <- lapply(seq_len(n), function(j) setdiff(touching[[j]], j))
  visit_order <- order(-lengths(touching), biome_id, ids)
  assigned <- rep(NA_integer_, n)
  for (j in visit_order) {
    used <- assigned[!is.na(assigned)]
    options <- setdiff(family_idx[[biome_id[j]]], used)
    if (!length(options)) {
      stop("Exhausted muted-color candidates for BIOME ", biome_id[j])
    }
    neighbor_ref <- assigned[touching[[j]]]
    neighbor_ref <- neighbor_ref[!is.na(neighbor_ref)]
    family_ref <- assigned[which(biome_id == biome_id[j])]
    family_ref <- family_ref[!is.na(family_ref)]
    score <- 2.0 * nearest_lab(options, neighbor_ref) +
      0.36 * nearest_lab(options, family_ref) +
      0.025 * nearest_lab(options, used)
    # Prefer readable medium-light shades when perceptual scores tie.
    shade <- lab[options, 1]
    score <- score - 0.025 * abs(shade - 75)
    assigned[j] <- options[which.max(score)]
  }
  colors <- stats::setNames(all_colors[assigned], ids)
  stopifnot(length(colors) == n, !anyDuplicated(unname(colors)))
  colors
}

make_region_colors <- function(regions, config) {
  assign_region_colors(
    ids = as.character(regions$REGION_ID),
    biome_id = as.integer(regions$BIOME_ID),
    touching = sf::st_intersects(regions, sparse = TRUE),
    family = make_biome_palettes(config)
  )
}

# 5. Build the global map -------------------------------------

build_map <- function(regions, source_regions, biomes, world, frame,
                      labels, colors, plot_limits, label_limits, config) {
  p <- ggplot() +
    geom_sf(
      data = frame, fill = config$ocean_color,
      color = config$frame_color, linewidth = config$frame_linewidth
    ) +
    geom_sf(data = world, fill = config$land_color, color = NA) +
    geom_sf(data = regions, aes(fill = REGION_ID), color = NA)
  
  if (config$draw_source_boundaries) {
    p <- p + geom_sf(
      data = source_regions, fill = NA,
      color = grDevices::adjustcolor(config$source_color,
                                     alpha.f = config$source_linealpha),
      linewidth = config$source_linewidth
    )
  }
  
  p +
    geom_sf(
      data = regions, fill = NA,
      color = grDevices::adjustcolor(config$region_color,
                                     alpha.f = config$region_linealpha),
      linewidth = config$region_linewidth
    ) +
    geom_sf(
      data = biomes, fill = NA,
      color = grDevices::adjustcolor(config$biome_color,
                                     alpha.f = config$biome_linealpha),
      linewidth = config$biome_linewidth
    ) +
    # Keep every visible ID eligible for placement, even in crowded areas.
    ggrepel::geom_label_repel(
      data = labels,
      aes(x = X, y = Y, label = LABEL),
      inherit.aes = FALSE,
      family = config$font_family,
      fontface = config$label_face,
      size = config$label_size,
      color = config$label_text_color,
      fill = grDevices::adjustcolor(
        config$label_fill, alpha.f = config$label_fill_alpha),
      label.size = config$label_border_size,
      label.padding = grid::unit(config$label_padding, "lines"),
      label.r = grid::unit(0.09, "lines"),
      box.padding = config$label_box_padding,
      point.padding = config$label_point_padding,
      segment.color = config$segment_color,
      segment.size = config$segment_linewidth,
      segment.alpha = config$segment_alpha,
      min.segment.length = grid::unit(0, "mm"),
      force = config$label_force,
      force_pull = config$label_force_pull,
      max.overlaps = Inf,
      max.iter = config$label_max_iter,
      max.time = config$label_max_time,
      seed = config$seed,
      xlim = label_limits$x,
      ylim = label_limits$y,
      show.legend = FALSE
    ) +
    # Suppress the 155-region guide. The separate key uses BIOME_ID.
    scale_fill_manual(values = colors, guide = "none") +
    coord_sf(
      crs = sf::st_crs(config$map_crs),
      default_crs = NULL,
      datum = NA,
      label_axes = "----",
      xlim = plot_limits$x,
      ylim = plot_limits$y,
      expand = FALSE,
      clip = "on"
    ) +
    labs(
      title = NULL, subtitle = NULL, caption = NULL,
      tag = NULL, x = NULL, y = NULL, fill = NULL
    ) +
    theme_void(base_size = 18, base_family = config$font_family) +
    theme(
      text = element_text(family = config$font_family, color = "black"),
      plot.title = element_blank(),
      plot.subtitle = element_blank(),
      plot.caption = element_blank(),
      plot.tag = element_blank(),
      axis.title = element_blank(),
      axis.text = element_blank(),
      axis.ticks = element_blank(),
      axis.line = element_blank(),
      panel.grid = element_blank(),
      panel.border = element_blank(),
      legend.position = "none",
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA),
      plot.margin = margin(3, 3, 3, 3, unit = "pt")
    )
}

# 6. Numbered biome key and single-page export -----------------

make_biome_key <- function(config, visible_biomes = 1:13) {
  ids <- sort(unique(as.integer(visible_biomes)))
  stopifnot(length(ids) > 0L, all(ids %in% 1:13),
            length(config$biome_names) == 13L)
  # A single midtone from each family describes the biome. Differences
  # in shade on the map only distinguish individual modeling regions.
  data.frame(
    id = ids,
    name = config$biome_names[ids],
    fill = grDevices::hcl(
      h = config$family_hue[ids], c = config$chroma[2L],
      l = config$luminance[1L], fixup = TRUE
    ),
    stringsAsFactors = FALSE
  )
}

layout_biome_key <- function(key, config) {
  # Measure the actual output font. Each row is centered independently.
  # Thirteen items use two rows: 1 to 7, then 8 to 13.
  n <- nrow(key)
  per_row <- if (n <= 7L) n else ceiling(n / 2)
  rows <- split(seq_len(n), ceiling(seq_len(n) / per_row))
  page_mm <- config$width_in * 25.4
  usable <- page_mm - 2 * config$legend_margin_mm
  prefix <- config$legend_key_width_mm + config$legend_name_gap_mm
  size_mm <- config$legend_size
  min_gap <- 3.0
  repeat {
    gp <- grid::gpar(
      fontfamily = config$font_family, fontface = "plain",
      fontsize = size_mm * 72.27 / 25.4, col = config$legend_text_color
    )
    widths <- vapply(key$name, function(label) {
      tg <- grid::textGrob(label, gp = gp)
      grid::convertWidth(grid::grobWidth(tg), "mm", valueOnly = TRUE)
    }, numeric(1L), USE.NAMES = FALSE)
    items <- widths + prefix
    required <- vapply(rows, function(i) {
      sum(items[i]) + min_gap * (length(i) - 1L)
    }, numeric(1L))
    if (max(required) <= usable) break
    # Only an unusually wide font or a narrower custom page needs this.
    # The on-map label size always stays at config$label_size.
    size_mm <- size_mm - 0.1
    if (size_mm < 4) stop("Increase width_in or shorten the biome names.")
  }
  key$x_mm <- numeric(n)
  key$y_npc <- numeric(n)
  key$text_width_mm <- widths
  centers <- if (length(rows) == 1L) 0.5 else c(0.70, 0.30)
  for (r in seq_along(rows)) {
    idx <- rows[[r]]
    count <- length(idx)
    gap <- min(config$legend_item_gap_mm,
               (usable - sum(items[idx])) / max(count - 1L, 1L))
    extent <- sum(items[idx]) + gap * (count - 1L)
    offsets <- c(0, cumsum(items[idx] + gap))[seq_len(count)]
    key$x_mm[idx] <- (page_mm - extent) / 2 + offsets
    key$y_npc[idx] <- centers[r]
  }
  list(entries = key, gp = gp, size_mm = size_mm)
}

biome_key_grob <- function(layout, config) {
  key <- layout$entries
  # Store horizontal positions as fractions so the saved plot can be redrawn.
  page_mm <- config$width_in * 25.4
  tile <- config$legend_key_width_mm
  x <- key$x_mm
  y <- key$y_npc
  grid::grobTree(
    grid::rectGrob(
      x = (x + tile / 2) / page_mm, y = y,
      width = tile / page_mm,
      height = config$legend_key_height_mm / (config$legend_height_in * 25.4),
      gp = grid::gpar(fill = key$fill, col = NA)
    ),
    grid::textGrob(as.character(key$id), x = (x + tile / 2) / page_mm,
                   y = y, gp = layout$gp),
    grid::textGrob(key$name, x = (x + tile + config$legend_name_gap_mm) / page_mm,
                   y = y, just = c("left", "centre"), gp = layout$gp),
    name = "biome-key"
  )
}

combine_map_and_key <- function(map_grob, key_grob, config) {
  fraction <- config$height_in / (config$height_in + config$legend_height_in)
  grid::grobTree(
    grid::grobTree(map_grob, vp = grid::viewport(
      y = 1, height = fraction, just = c("centre", "top")
    )),
    grid::grobTree(key_grob, vp = grid::viewport(
      y = 0, height = 1 - fraction, just = c("centre", "bottom")
    )),
    name = "model-regions-with-biomes"
  )
}

save_map_with_key <- function(map, key, filename, config) {
  ragg::agg_png(
    filename = filename, width = config$width_in,
    height = config$height_in + config$legend_height_in,
    units = "in", res = config$dpi, background = "white"
  )
  on.exit(grDevices::dev.off(), add = TRUE)
  grid::grid.newpage()
  layout <- layout_biome_key(key, config)
  combined <- combine_map_and_key(
    ggplot2::ggplotGrob(map), biome_key_grob(layout, config), config
  )
  grid::grid.draw(combined)
  message("Biome key entries: ", nrow(key),
          " | Map label size: ", config$label_size, " mm",
          " | Key text size: ", round(layout$size_mm, 1), " mm")
  invisible(combined)
}

# 7. Read, prepare, and export one PNG -------------------------

main <- function(config) {
  if (!file.exists(config$input_gpkg)) {
    stop("Input file does not exist: ", config$input_gpkg, call. = FALSE)
  }
  output_dir <- file.path(dirname(config$input_gpkg), config$output_folder)
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  layers <- sf::st_layers(config$input_gpkg)$name
  if (!config$layer_name %in% layers) {
    if (length(layers) != 1L) {
      stop("Set layer_name to one of: ", paste(layers, collapse = ", "))
    }
    config$layer_name <- layers[1]
  }
  
  # model_regions is already dissolved to one model per REGION_ID in the new R output.
  # It holds final BIOME_ID (1:13), not the legacy BIOME12_ID.
  raw <- sf::st_read(config$input_gpkg,
                     layer = config$layer_name, quiet = TRUE)
  # Only REGION_ID and a valid biome field are essential for this map.
  # The latest R registry normally provides REGION_NAME/MODEL_KEY/MODEL_LEVEL,
  # but some exported GPKG variants omit MODEL_KEY. Rebuild display-only
  # metadata rather than failing on these optional attributes.
  if (!nrow(raw) || !"REGION_ID" %in% names(raw)) {
    stop("model_regions is empty or REGION_ID is missing. Available fields: ",
         paste(names(raw), collapse = ", "), call. = FALSE)
  }
  if (is.na(sf::st_crs(raw))) stop("The input model_regions has no CRS.")
  raw <- standardize_biome(raw)
  raw$REGION_ID <- trimws(as.character(raw$REGION_ID))
  if (anyNA(raw$REGION_ID) || any(!nzchar(raw$REGION_ID))) {
    stop("Invalid/blank REGION_ID found in model_regions.", call. = FALSE)
  }
  if (!"REGION_NAME" %in% names(raw)) {
    message("REGION_NAME absent; using REGION_ID for display metadata.")
    raw$REGION_NAME <- raw$REGION_ID
  }
  if (!"MODEL_KEY" %in% names(raw)) {
    message("MODEL_KEY absent; using REGION_ID for display metadata only.")
    raw$MODEL_KEY <- raw$REGION_ID
  }
  if (!"MODEL_LEVEL" %in% names(raw)) {
    message("MODEL_LEVEL absent; setting UNKNOWN (does not affect drawing).")
    raw$MODEL_LEVEL <- "UNKNOWN"
  }
  mandatory <- c("REGION_ID", "REGION_NAME", "MODEL_KEY", "MODEL_LEVEL")
  required <- c(mandatory, "BIOME_ID")
  for (field in mandatory[-1]) {
    raw[[field]] <- trimws(as.character(raw[[field]]))
    missing_text <- is.na(raw[[field]]) | !nzchar(raw[[field]])
    if (any(missing_text)) raw[[field]][missing_text] <- raw$REGION_ID[missing_text]
  }
  message("Model region rows: ", nrow(raw),
          " | Unique REGION_ID: ", length(unique(raw$REGION_ID)),
          " | BIOME count: ", length(unique(raw$BIOME_ID)))
  
  # In the new GPKG, original ECO boundaries are in source_ecoregions.
  # Use these for the fine, translucent white boundary overlay, when present.
  if (isTRUE(config$draw_source_boundaries) &&
      config$source_layer_name %in% layers) {
    source_raw <- sf::st_read(config$input_gpkg,
                              layer = config$source_layer_name, quiet = TRUE)
    if (!nrow(source_raw) || is.na(sf::st_crs(source_raw))) {
      warning("source_ecoregions is empty or lacks CRS; using model_regions borders.")
      source_raw <- raw
    } else {
      message("Source ecoregion geometry rows: ", nrow(source_raw))
    }
  } else {
    if (isTRUE(config$draw_source_boundaries)) {
      message("No source_ecoregions layer: source overlay will use model_regions.")
    }
    source_raw <- raw
  }
  
  input_ids <- sort(unique(raw$REGION_ID))
  metadata <- sf::st_drop_geometry(raw)[, required, drop = FALSE]
  check <- metadata %>%
    group_by(REGION_ID) %>%
    summarise(across(all_of(setdiff(required, "REGION_ID")), n_distinct),
              .groups = "drop")
  if (any(as.matrix(check[, -1, drop = FALSE]) != 1L)) {
    stop("Conflicting metadata: each REGION_ID must belong to one biome.")
  }
  metadata <- metadata[!duplicated(metadata$REGION_ID), , drop = FALSE]
  previous_s2 <- sf::sf_use_s2()
  on.exit(suppressMessages(sf::sf_use_s2(previous_s2)), add = TRUE)
  suppressMessages(sf::sf_use_s2(FALSE))
  
  message("Projecting source polygons and preserving all regions...")
  model_polygons <- project_polygons(raw, config$map_crs)
  assert_ids(input_ids, model_polygons$REGION_ID, "Projection")
  source_regions <- if (isTRUE(config$draw_source_boundaries)) {
    project_polygons(source_raw, config$map_crs)
  } else {
    model_polygons
  }
  regions <- model_polygons %>%
    select(REGION_ID) %>%
    group_by(REGION_ID) %>%
    summarise(do_union = TRUE, .groups = "drop") %>%
    left_join(metadata, by = "REGION_ID")
  regions <- polygon_only(regions)
  assert_ids(input_ids, regions$REGION_ID, "Region dissolve")
  stopifnot(!anyDuplicated(regions$REGION_ID))
  regions <- regions[match(input_ids, regions$REGION_ID), ]
  
  # The BIOME_ID domain is the final 13-class WWF scheme from the R split.
  # This is NOT a spatial merge by MODEL_LEVEL; it is a BIOME boundary layer.
  biomes <- regions %>%
    select(BIOME_ID) %>%
    group_by(BIOME_ID) %>%
    summarise(do_union = TRUE, .groups = "drop")
  biomes <- polygon_only(biomes)
  biome_ids <- sort(unique(regions$BIOME_ID))
  assert_ids(biome_ids, biomes$BIOME_ID, "Biome dissolve")
  
  # Assign colors before display clipping to preserve the original palette.
  message("Assigning region colors...")
  colors <- make_region_colors(regions, config)
  assert_ids(input_ids, names(colors), "Color assignment")
  
  world <- project_polygons(
    sf::st_as_sf(rnaturalearthdata::countries110), config$map_crs
  )
  # CROP the map canvas itself at the Antarctic cutoff, not just its polygons.
  frame <- make_world_frame(config$map_crs, config$antarctica_cutoff_lat)
  
  # Keep the original boundaries and attributes; clip only the display layers.
  display_mask <- make_display_mask(frame, config$antarctica_cutoff_lat)
  regions_plot <- clip_display_geometry(regions, display_mask)
  source_plot <- clip_display_geometry(source_regions, display_mask)
  biomes_plot <- clip_display_geometry(biomes, display_mask)
  world_plot <- clip_display_geometry(world, display_mask)
  
  if (!nrow(regions_plot)) {
    stop("No modeling regions remain in the display area.", call. = FALSE)
  }
  visible_ids <- sort(unique(regions_plot$REGION_ID))
  visible_biomes <- sort(unique(regions_plot$BIOME_ID))
  assert_ids(visible_ids, regions_plot$REGION_ID, "Display geometry")
  assert_ids(visible_biomes, biomes_plot$BIOME_ID, "Display biomes")
  stopifnot(!anyDuplicated(regions_plot$REGION_ID))
  
  # Recompute anchors from visible parts, including shared northern regions.
  labels <- make_label_data(regions_plot)
  assert_ids(visible_ids, labels$REGION_ID, "Visible label preparation")
  stopifnot(!anyDuplicated(labels$REGION_ID))
  if (any(!is.finite(labels$X)) || any(!is.finite(labels$Y))) {
    stop("Non-finite label coordinates were found.", call. = FALSE)
  }
  
  plot_limits <- map_limits(frame, padding = 0.006)
  label_limits <- make_label_limits(frame, config$label_inset)
  label_limits$y[1] <- max(
    label_limits$y[1],
    as.numeric(sf::st_bbox(display_mask)["ymin"]) +
      diff(plot_limits$y) * config$label_inset
  )
  
  global_map <- build_map(
    regions_plot, source_plot, biomes_plot, world_plot, frame,
    labels, colors, plot_limits, label_limits, config
  )
  
  output_png <- file.path(output_dir, config$output_file)
  key <- make_biome_key(config, visible_biomes)
  message("Rendering the map and its numbered biome key...")
  combined <- save_map_with_key(global_map, key, output_png, config)
  
  message("Input model regions: ", length(input_ids))
  message("Model regions mapped: ", nrow(regions_plot))
  message("Region labels prepared: ", nrow(labels), " / ", length(visible_ids))
  message("Source boundary polygons: ", nrow(source_plot))
  message("Unique visible colors: ", length(unique(unname(colors[visible_ids]))))
  message("Biomes represented: ", length(visible_biomes))
  message("Region IDs and label inputs verified. Inspect dense label clusters in the PNG.")
  message("Saved PNG: ", normalizePath(output_png, winslash = "/"))
  
  invisible(list(
    plot = combined,
    map = global_map,
    legend = key,
    regions = regions_plot,
    all_regions = regions,
    labels = labels,
    colors = colors,
    output_png = output_png
  ))
}

# 8. Run ------------------------------------------------------

map_result <- main(config)
