# ============================================================
# Global sample plot distribution: Robinson projection
# GLOBMAP FTC 2021: fractional tree cover, not a 0/1 mask.
# Blue ocean, sand land, green forest, berry sample points.
# No country borders. Export one high-resolution PNG.
# ============================================================

# 1. Packages -------------------------------------------------
packages <- c("data.table", "ggplot2", "maps", "terra", "sf")
for (pkg in packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
}
library(data.table)
library(ggplot2)

# 2. File paths and display settings ---------------------------
input_file <- "C:/Users/h1878/Desktop/age_2020/fina_data/V5_01_FINAL_AGE_AGB_BIOME.csv"
tif_path <- "D:/方法代码/森林覆盖度数据/GLOBMAPFTC2021.tif"
output_dir <- "C:/Users/h1878/Desktop/age_2020/AGE_AGB_Maps"
output_png <- file.path(output_dir, "Global_Sample_Plot_Distribution.png")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
stopifnot(file.exists(input_file), file.exists(tif_path))

ROBINSON_CRS <- "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"
MAP_LAT <- c(-59, 83)          # Same displayed latitude range as before
TREE_COVER_THRESHOLD <- 20
FOREST_DISPLAY_RES <- 0.10    # Original aggregation grid, in degrees
ROBINSON_DISPLAY_RES <- 10000 # Projected display grid, in metres

# Convert longitude/latitude to Robinson x/y (metres).
project_xy <- function(lon, lat) {
  points <- sf::st_as_sf(
    data.frame(lon = lon, lat = lat),
    coords = c("lon", "lat"), crs = 4326
  )
  xy <- sf::st_coordinates(sf::st_transform(points, ROBINSON_CRS))
  if (any(!is.finite(xy))) stop("Coordinate transformation failed.")
  data.frame(x = xy[, 1], y = xy[, 2])
}

# 3. Read sample locations ------------------------------------
required <- c("Latitude", "Longitude", "AGE", "AGB")
dt <- data.table::fread(
  input_file, na.strings = c("", "NA", "N/A", "NaN", "NULL")
)
names(dt) <- trimws(names(dt))
actual <- names(dt)[match(tolower(required), tolower(names(dt)))]
if (anyNA(actual)) {
  stop("Missing required columns: ",
       paste(required[is.na(actual)], collapse = ", "))
}
data.table::setnames(dt, old = actual, new = required)
for (v in required) {
  data.table::set(
    dt, j = v, value = suppressWarnings(as.numeric(dt[[v]]))
  )
}

valid <- dt[
  is.finite(Latitude) & is.finite(Longitude) &
    is.finite(AGE) & is.finite(AGB) &
    Latitude >= -90 & Latitude <= 90 &
    Longitude >= -180 & Longitude <= 180
]
if (nrow(valid) == 0L) stop("No valid plot coordinates found.")

n_valid <- nrow(valid)
plot_points <- unique(
  valid[, .(Longitude, Latitude)], by = c("Longitude", "Latitude")
)
cat("Valid observations:", n_valid, "\n")
cat("Unique plotted locations:", nrow(plot_points), "\n")

# This only applies the original map window; n_valid stays unchanged.
points_in_view <- plot_points[
  Latitude >= MAP_LAT[1] & Latitude <= MAP_LAT[2]
]
if (nrow(points_in_view) == 0L) stop("No sample locations in the map window.")
points_robin <- project_xy(points_in_view$Longitude, points_in_view$Latitude)

# 4. Curved map frame and land --------------------------------
# Densify the edges before projection to retain Robinson's curved sides.
lon_edge <- seq(-180, 180, by = 0.5)
lat_edge <- seq(MAP_LAT[1], MAP_LAT[2], by = 0.5)
frame_ll <- rbind(
  cbind(lon_edge, MAP_LAT[1]),
  cbind(180, lat_edge),
  cbind(rev(lon_edge), MAP_LAT[2]),
  cbind(-180, rev(lat_edge))
)
frame_xy <- as.matrix(project_xy(frame_ll[, 1], frame_ll[, 2]))
map_frame <- sf::st_sfc(
  sf::st_polygon(list(frame_xy)), crs = ROBINSON_CRS
)
map_bbox <- sf::st_bbox(map_frame)

# Wrap at the date line before projection; do not draw country borders.
world_ll <- sf::st_as_sf(
  maps::map("world", plot = FALSE, fill = TRUE, wrap = c(-180, 180))
)
world_robin <- sf::st_transform(sf::st_geometry(world_ll), ROBINSON_CRS)
world_robin <- sf::st_intersection(sf::st_make_valid(world_robin), map_frame)

# 5. Prepare fractional tree cover ----------------------------
forest_src <- terra::rast(tif_path)
if (terra::nlyr(forest_src) > 1L) {
  warning("Multiple raster bands: using the first band.")
  forest_src <- forest_src[[1]]
}
if (!nzchar(terra::crs(forest_src))) stop("Forest raster CRS is missing.")
cat("Forest source:\n")
print(forest_src)

# Keep the original equal-angle aggregation and threshold definition.
template <- terra::rast(
  xmin = -180, xmax = 180, ymin = -60, ymax = 84,
  resolution = FOREST_DISPLAY_RES, crs = "EPSG:4326"
)
cat("Aggregating fractional tree cover for map display...\n")
if (terra::same.crs(forest_src, template)) {
  forest_view <- terra::resample(forest_src, template, method = "average")
} else {
  forest_view <- terra::project(forest_src, template, method = "average")
}

observed_max <- as.numeric(
  terra::global(forest_view, "max", na.rm = TRUE)[1, 1]
)
if (!is.finite(observed_max) || observed_max <= 0) {
  stop("No positive tree-cover values found after aggregation.")
}
if (observed_max <= 1.00001) {
  warning("Values appear to use 0-1 fractions; converting to percentages for display.")
  forest_view <- forest_view * 100
  observed_max <- observed_max * 100
}
if (observed_max > 100.001) {
  stop("Tree-cover values exceed 100. Check the TIFF NoData code and scale factor.")
}
cat("Maximum aggregated tree cover (%):", round(observed_max, 2), "\n")

forest_mask <- terra::ifel(forest_view >= TREE_COVER_THRESHOLD, 1, NA)

# A regular projected grid is required for geom_raster().
# Nearest neighbour preserves the already-thresholded forest mask.
robin_template <- terra::rast(
  xmin = floor(unname(map_bbox["xmin"]) / ROBINSON_DISPLAY_RES) * ROBINSON_DISPLAY_RES,
  xmax = ceiling(unname(map_bbox["xmax"]) / ROBINSON_DISPLAY_RES) * ROBINSON_DISPLAY_RES,
  ymin = floor(unname(map_bbox["ymin"]) / ROBINSON_DISPLAY_RES) * ROBINSON_DISPLAY_RES,
  ymax = ceiling(unname(map_bbox["ymax"]) / ROBINSON_DISPLAY_RES) * ROBINSON_DISPLAY_RES,
  resolution = ROBINSON_DISPLAY_RES, crs = ROBINSON_CRS
)
cat("Projecting forest display raster to Robinson...\n")
forest_robin <- terra::project(
  forest_mask, robin_template, method = "near", mask = TRUE
)
forest_robin <- terra::mask(
  forest_robin, terra::vect(sf::st_sf(geometry = map_frame))
)
forest_df <- terra::as.data.frame(forest_robin, xy = TRUE, na.rm = TRUE)
if (nrow(forest_df) == 0L) {
  stop("No displayed forest cells. Inspect raster values and threshold.")
}
names(forest_df) <- c("x", "y", "forest_flag")
forest_df$forest_flag <- NULL
cat("Forest display cells:", nrow(forest_df), "\n")

# 6. Graticules and geographic labels -------------------------
lon_breaks <- seq(-180, 180, by = 60)
lat_breaks <- seq(-60, 80, by = 20)
lat_breaks <- lat_breaks[lat_breaks >= MAP_LAT[1] & lat_breaks <= MAP_LAT[2]]

make_line <- function(lon, lat) {
  sf::st_linestring(as.matrix(project_xy(lon, lat)))
}
grid_lines <- c(
  lapply(lon_breaks, function(lon) make_line(lon, lat_edge)),
  lapply(lat_breaks, function(lat) make_line(lon_edge, lat))
)
graticule_robin <- sf::st_sfc(grid_lines, crs = ROBINSON_CRS)

lon_labels <- function(x) ifelse(
  x == 0, "0\u00b0", paste0(abs(x), "\u00b0", ifelse(x < 0, "W", "E"))
)
lat_labels <- function(y) ifelse(
  y == 0, "0\u00b0", paste0(abs(y), "\u00b0", ifelse(y < 0, "S", "N"))
)
lon_text <- project_xy(lon_breaks, MAP_LAT[1])
lon_text$y <- lon_text$y - 300000
lon_text$label <- lon_labels(lon_breaks)
lat_text <- project_xy(-180, lat_breaks)
lat_text$x <- lat_text$x - 260000
lat_text$label <- lat_labels(lat_breaks)

# Original legend positions, converted from lon/lat to metres.
legend_xy <- project_xy(c(-30, 14, 23, 85), rep(-50, 4))
forest_key <- project_xy(
  c(77, 80, 80, 77), c(-51.5, -51.5, -48.5, -48.5)
)

# 7. Colors and styles ----------------------------------------
sea_color <- "#CBE4F1"
land_color <- "#D6C9AC"
forest_color <- "#3F825C"
grid_color <- "#B8D7E3"
point_color <- "#A23F61"
text_color <- "#26343A"
font_family <- "Arial"
point_size <- 1.6
point_alpha <- 0.78

map_theme <- theme_minimal(base_family = font_family, base_size = 13) +
  theme(
    plot.background = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA),
    panel.grid = element_blank(),
    panel.border = element_blank(),
    axis.title = element_blank(),
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    legend.position = "none",
    plot.title = element_blank(),
    plot.subtitle = element_blank(),
    plot.margin = margin(12, 12, 10, 10)
  )

# 8. Build map ------------------------------------------------
# Every layer below uses Robinson coordinates in metres.
p <- ggplot() +
  geom_sf(data = map_frame, fill = sea_color, colour = NA) +
  geom_sf(data = graticule_robin, colour = grid_color, linewidth = 0.28) +
  geom_sf(data = world_robin, fill = land_color, colour = NA) +
  geom_raster(
    data = forest_df, aes(x = x, y = y),
    fill = forest_color, alpha = 0.94, interpolate = FALSE
  ) +
  geom_point(
    data = points_robin, aes(x = x, y = y),
    colour = point_color, size = point_size,
    alpha = point_alpha, shape = 16, stroke = 0
  ) +
  geom_text(
    data = lon_text, aes(x = x, y = y, label = label),
    family = font_family, size = 11 / (72.27 / 25.4), colour = text_color
  ) +
  geom_text(
    data = lat_text, aes(x = x, y = y, label = label), hjust = 1,
    family = font_family, size = 11 / (72.27 / 25.4), colour = text_color
  ) +
  annotate(
    "text", x = legend_xy$x[1], y = legend_xy$y[1],
    label = paste0("N = ", n_valid), hjust = 0, vjust = 0.5,
    family = font_family, fontface = "plain", size = 4.8, colour = text_color
  ) +
  annotate(
    "point", x = legend_xy$x[2], y = legend_xy$y[2],
    colour = point_color, size = 3.8, alpha = 1, shape = 16
  ) +
  annotate(
    "text", x = legend_xy$x[3], y = legend_xy$y[3],
    label = "Sample plots", hjust = 0, vjust = 0.5,
    family = font_family, fontface = "plain", size = 4.8, colour = text_color
  ) +
  geom_polygon(data = forest_key, aes(x = x, y = y), fill = forest_color, colour = NA) +
  annotate(
    "text", x = legend_xy$x[4], y = legend_xy$y[4],
    label = "Forest cover", hjust = 0, vjust = 0.5,
    family = font_family, fontface = "plain", size = 4.8, colour = text_color
  ) +
  coord_sf(
    crs = ROBINSON_CRS, default_crs = NULL, datum = NA,
    xlim = unname(map_bbox[c("xmin", "xmax")]) + c(-1000000, 400000),
    ylim = unname(map_bbox[c("ymin", "ymax")]) + c(-700000, 250000),
    expand = FALSE, clip = "on"
  ) +
  map_theme

# 9. Export one PNG -------------------------------------------
if (requireNamespace("ragg", quietly = TRUE)) {
  ggsave(
    output_png, plot = p, device = ragg::agg_png,
    width = 12, height = 7, units = "in",
    dpi = 500, bg = "white", limitsize = FALSE
  )
} else {
  ggsave(
    output_png, plot = p, device = "png",
    width = 12, height = 7, units = "in",
    dpi = 500, bg = "white", limitsize = FALSE
  )
}

print(p)
cat("\nMap exported to:\n", output_png, "\n")
