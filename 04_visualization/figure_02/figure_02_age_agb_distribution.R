#!/usr/bin/env Rscript
# Forest age structure and aboveground biomass
# Run with Source in RStudio, or from a terminal:
#   Rscript Forest_age_AGB.R [input.csv] [output_folder]
# Requires R >= 4.1 with Cairo, PNG and TIFF support. No add-on packages.
# All sample sizes count records, without area weighting or site aggregation.
# The PDF, PNG and TIFF use a separate stem from the previous figure.
# The returned figure_data contains the plotted records and age-bin medians.

library(grid)

# 1. User settings ------------------------------------------------------------
INPUT_CSV <- "C:/Users/h1878/Desktop/age_2020/fina_data/V5_01_FINAL_AGE_AGB_BIOME.csv"
OUTPUT_DIR <- NULL  # NULL places the files in base_data_plot beside the CSV.
STEM <- "Forest_age_AGB"
FIELDS <- c(age = "AGE", agb = "AGB", biome = "BIOME")
FONT <- if (.Platform$OS.type == "windows") "Arial" else "sans"
# Plotmath keeps the exponent portable. Confirm Mg per hectare with the source.
AGB_LABEL <- expression(AGB~"("*Mg~ha^{-1}*")")
PNG_DPI <- 300
TIFF_DPI <- 600
WIDTH_MM <- 160
HEIGHT_MM <- 164

# The numeric IDs follow the source table. Change these if the coding changes.
BIOME_NAMES <- c(
  "Tropical moist forest", "Tropical dry forest", "Tropical conifer forest",
  "Temperate broadleaf forest", "Temperate conifer forest", "Boreal forest",
  "Tropical savanna and shrubland", "Temperate grassland", "Flooded grassland",
  "Montane grassland", "Tundra and ice", "Mediterranean forest",
  "Desert and xeric shrubland"
)
SORT_BY_MEDIAN <- TRUE  # Keep original sorting; the median column is not drawn.
AGE_BREAKS <- c(0, 30, 60, 90, 120, 150, 200, 300)
AGE_MAX <- max(AGE_BREAKS)
AGE_LABELS <- c("0\u201330", "30\u201360", "60\u201390", "90\u2013120",
                "120\u2013150", "150\u2013200", ">200")
AGE_COLS <- c("#FADE9F", "#BDCF9F", "#75C1AD", "#39A2A0",
              "#207D90", "#2B5376", "#272B4E")
DENSITY_COLS <- c("#EDF3F5", "#CDE2E9", "#94C7D2", "#4DA5B5",
                  "#237492", "#264675", "#161E41")
ACCENT <- "#D24B23"
INK <- "#172934"
MUTED <- "#445862"
RULE <- "#BBC9CE"

# Panel b uses the same upper-tail and trend-support rules as the source plot.
AGB_HARD_MAX <- 1600
AGB_UPPER_Q <- 0.997
AGB_VIEW_MAX <- 650
AGE_BIN_WIDTH <- 12
TREND_TAIL_Q <- 0.985
HEX_COLUMNS <- 150L
Y_SCALE <- "sqrt"  # Choose "linear" or "sqrt".
TREND <- "median"  # Use "source_spline" only to compare with the original fit.

# 2. Read only the three required columns ------------------------------------
read_records <- function(path) {
  if (!file.exists(path) || dir.exists(path)) stop("Input CSV not found: ", path)
  cols <- names(read.csv(path, nrows = 0, check.names = FALSE))
  clean <- tolower(trimws(sub("^\ufeff", "", cols)))
  index <- match(tolower(FIELDS), clean)
  if (anyNA(index) || anyDuplicated(index) ||
      any(vapply(clean[index], function(k) sum(clean == k) != 1L, logical(1)))) {
    stop("Expected one column for each of: ", paste(FIELDS, collapse = ", "))
  }
  classes <- rep("NULL", length(cols))
  classes[index] <- "character"
  x <- read.csv(path, colClasses = classes, check.names = FALSE,
                na.strings = c("", "NA", "N/A", "NaN", "NULL"),
                comment.char = "", stringsAsFactors = FALSE)
  x <- x[, match(index, sort(index)), drop = FALSE]
  names(x) <- names(FIELDS)
  x[] <- lapply(x, function(v) suppressWarnings(as.numeric(v)))
  ok <- with(x, is.finite(age) & age > 0 & age <= AGE_MAX &
               is.finite(agb) & agb >= 0 & biome %in% seq_along(BIOME_NAMES))
  message(sprintf("Read %d rows. Excluded %d invalid rows.", nrow(x), sum(!ok)))
  if (!any(ok)) stop("No eligible observations.")
  x[ok, , drop = FALSE]
}

# 3. Summaries for the two panels --------------------------------------------
age_composition <- function(x) {
  # Right-closed intervals: (0, 30], (30, 60], ..., (200, 300].
  ids <- sort(unique(x$biome))
  bins <- cut(x$age, AGE_BREAKS, right = TRUE, labels = AGE_LABELS)
  counts <- table(factor(x$biome, levels = ids), bins)
  med <- as.numeric(tapply(x$age, x$biome, median))
  i <- if (SORT_BY_MEDIAN) order(med, ids) else seq_along(ids)
  n <- rowSums(counts)
  fractions <- counts / n
  stopifnot(sum(counts) == nrow(x), all(abs(rowSums(fractions) - 1) < 1e-10))
  list(labels = BIOME_NAMES[ids[i]], med = med[i], n = n[i],
       share = fractions[i, , drop = FALSE])
}

bin_medians <- function(s) {
  # The source data top-code older ages at 300. Keep them in the count map.
  z <- s[s$age < AGE_MAX, , drop = FALSE]
  if (nrow(z) < 250L) return(NULL)
  top <- min(240, quantile(z$age, TREND_TAIL_Q, names = FALSE))
  z <- z[z$age <= top, , drop = FALSE]
  bin <- floor((z$age - 1e-8) / AGE_BIN_WIDTH)
  groups <- split(seq_len(nrow(z)), bin)
  g <- data.frame(
    bin = as.integer(names(groups)),
    age = vapply(groups, function(i) median(z$age[i]), numeric(1)),
    agb = vapply(groups, function(i) median(z$agb[i]), numeric(1)),
    n = lengths(groups)
  )
  # Retain the best-supported continuous run of at least four bins.
  g <- g[g$n >= max(45L, ceiling(nrow(z) * 0.0018)), , drop = FALSE]
  if (nrow(g) < 4L) return(NULL)
  runs <- split(g, cumsum(c(TRUE, diff(g$bin) != 1L)))
  mass <- vapply(runs, function(u) if (nrow(u) >= 4L) sum(u$n) else 0, numeric(1))
  if (!any(mass > 0)) return(NULL)
  ans <- runs[[which.max(mass)]]
  ans$lower <- ans$bin * AGE_BIN_WIDTH
  ans$upper <- pmin(ans$lower + AGE_BIN_WIDTH, top)
  ans[, c("lower", "upper", "age", "agb", "n")]
}

# Optional reproduction of the smoothing used in the original figure.
trend_series <- function(med) {
  if (is.null(med) || TREND == "median") return(med)
  ages <- seq(min(med$age), max(med$age), length.out = 180L)
  fit <- tryCatch(smooth.spline(med$age, med$agb, w = sqrt(med$n), spar = 0.88),
                  error = function(e) NULL)
  pred <- if (!is.null(fit)) predict(fit, ages)$y else
    approx(med$age, med$agb, xout = ages)$y
  limits <- range(med$agb)
  margin <- max(4, diff(limits) * 0.08)
  pred <- pmax(limits[1] - margin, pmin(limits[2] + margin, pred))
  data.frame(age = ages, agb = pmax(0, pmin(AGB_VIEW_MAX, pred)))
}

prepare_panels <- function(x) {
  a <- age_composition(x)
  cap <- ave(x$agb, x$biome, FUN = function(v)
    min(AGB_HARD_MAX, quantile(v, AGB_UPPER_Q, names = FALSE)))
  s <- x[x$agb <= cap, c("age", "agb"), drop = FALSE]
  if (!nrow(s)) stop("No observations after the AGB filter.")
  # The viewing window never changes the bin medians. Off-scale values are
  # excluded from the count map, not pushed into the highest visible cells.
  med <- bin_medians(s)
  visible <- s[s$agb <= AGB_VIEW_MAX, , drop = FALSE]
  if (!nrow(visible)) stop("No observations in the AGB display range.")
  message(sprintf("Panel a: %d records in %d biomes.", nrow(x), length(a$n)))
  message(sprintf("Panel b: %d after filtering, %d above the window, %d plotted.",
                  nrow(s), nrow(s) - nrow(visible), nrow(visible)))
  if (is.null(med)) {
    message("Insufficient support for the median series.")
  } else {
    message("Age interval (lower, upper], median age, median AGB and count:")
    print(med, row.names = FALSE, digits = 6)
  }
  list(a = a, visible = visible, med = med, retained = nrow(s))
}

# 4. Hexagon counts in physical plot coordinates -----------------------------
# A regular triangular lattice is the union of two staggered rectangular
# grids. Pick the closest of the two candidate centres for every record.
# This gives one exact assignment per record, including at the frame edges.
make_hexagons <- function(x, y, w, columns) {
  dx <- w / columns
  dy <- dx * sqrt(3) / 2
  i0 <- round(x / dx)
  j0 <- 2 * round(y / (2 * dy))
  i1 <- floor(x / dx) + 0.5
  j1 <- 2 * floor(y / (2 * dy)) + 1
  use1 <- (x - dx*i1)^2 + (y - dy*j1)^2 < (x - dx*i0)^2 + (y - dy*j0)^2
  i <- ifelse(use1, i1, i0)
  j <- ifelse(use1, j1, j0)
  stride <- 2L * columns + 3L
  counts <- tabulate(as.integer(2 * i + j * stride + 1))
  occupied <- which(counts > 0) - 1L
  n <- counts[occupied + 1L]
  stopifnot(sum(n) == length(x))
  theta <- (0:5 + 0.5) * pi / 3
  r <- dx / sqrt(3)
  list(x = rep((occupied %% stride) * dx / 2, each = 6L) + r*cos(theta),
       y = rep((occupied %/% stride) * dy, each = 6L) + r*sin(theta),
       n = n)
}

density_key <- function(n) {
  # Logarithmic colour mapping; zero-count cells remain white.
  mx <- max(n)
  upper <- 10^max(1, ceiling(log10(mx)))
  colours <- colorRampPalette(DENSITY_COLS, space = "Lab")(256L)
  colour <- function(z) colours[1L + round(255 * log(z) / log(upper))]
  ticks <- 10^(0:floor(log10(upper)))
  list(fill = colour(n), colours = colours, ticks = ticks, upper = upper)
}

# 5. Drawing helpers. One native unit equals 1 mm at print size. --------------
mm <- function(x) unit(x, "native")
fmt <- function(x) format(x, big.mark = "", scientific = FALSE, trim = TRUE)
txt <- function(x, y, label, size = 7.5, colour = INK, face = "plain",
                align = "left", angle = 0) {
  grid.text(label, x = mm(x), y = mm(y), hjust = switch(align, left = 0,
                                                        centre = 0.5, right = 1), vjust = 0.5, rot = angle,
            gp = gpar(fontfamily = FONT, fontsize = size, col = colour,
                      fontface = face))
}
draw_rect <- function(x, y, w, h, fill) {
  grid.rect(x = mm(x), y = mm(y), width = mm(w), height = mm(h),
            just = c("left", "bottom"), gp = gpar(fill = fill, col = NA))
}
draw_rule <- function(x0, y0, x1, y1, col = RULE, lw = 0.65) {
  grid.segments(mm(x0), mm(y0), mm(x1), mm(y1),
                gp = gpar(col = col, lwd = lw, lineend = "butt"))
}
heading <- function(tag, title, y) {
  txt(3, y + 0.25, tag, 12, face = "bold")
  txt(10, y, title, 9.8, face = "bold")
}
median_line <- function(x, y, key = FALSE) {
  for (halo in c(TRUE, FALSE)) {
    grid.lines(mm(x), mm(y), gp = gpar(
      col = if (halo) "white" else ACCENT, lwd = if (halo) 3.8 else 1.95,
      linejoin = "round", lineend = "round"))
  }
  if (TREND != "median") return(invisible(NULL))
  if (key) {
    x <- mean(x)
    y <- mean(y)
  }
  grid.circle(mm(x), mm(y), r = mm(0.94),
              gp = gpar(col = "white", fill = ACCENT, lwd = 0.9))
}

# 6. Panel a: age composition and sample size -------------------------------
draw_composition <- function(a) {
  h <- HEIGHT_MM
  x0 <- 45
  x1 <- WIDTH_MM - 27  # Use the space released by the removed median column.
  xn <- WIDTH_MM - 3
  heading("a", " ", h - 5)
  
  key_y <- h - 13
  txt(3, key_y, "Age class (years)", 7.5, face = "bold")
  ks <- seq(32, WIDTH_MM - 19, length.out = length(AGE_COLS))
  draw_rect(ks, key_y - 1.35, 4.0, 2.7, AGE_COLS)
  txt(ks + 5.3, key_y, AGE_LABELS, 7.4)
  
  header <- h - 21.3
  pct <- seq(0, 1, 0.25)
  txt(3, header, "Biome", 7.3, MUTED, "bold")
  txt(x0 + pct * (x1 - x0), header, paste0(pct * 100, "%"), 7.1,
      MUTED, align = "centre")
  txt(xn, header, "Sample size", 7.1, MUTED, "bold", "right")
  
  y <- h - 26.4 - (seq_along(a$n) - 1) * 4.7
  bh <- 3.28
  txt(3, y, a$labels, 7.45)
  txt(xn, y, fmt(a$n), 7.45, INK, align = "right")
  for (i in seq_along(y)) {
    edges <- x0 + c(0, cumsum(a$share[i, ])) * (x1 - x0)
    draw_rect(head(edges, -1), y[i] - bh / 2, diff(edges), bh, AGE_COLS)
  }
  guides <- x0 + pct[2:4] * (x1 - x0)
  draw_rule(guides, min(y) - bh/2, guides, max(y) + bh/2, col = "#FFFFFFAA", lw = 0.6)
  draw_rule(x0 + pct * (x1 - x0), header - 2.25, x0 + pct * (x1 - x0),
            max(y) + bh / 2 + 0.25, col = MUTED, lw = 0.55)
  draw_rule(3, min(y) - 3.8, xn, min(y) - 3.8, lw = 0.55)
}

# 7. Panel b: count map and directly observed medians ------------------------
draw_biomass <- function(p) {
  title_y <- HEIGHT_MM - 94 + (13 - length(p$a$n)) * 4.7
  heading("b", " ", title_y)
  series <- trend_series(p$med)
  if (!is.null(series)) {
    median_line(WIDTH_MM - c(91, 82), rep(title_y, 2), key = TRUE)
    label <- if (TREND == "median") sprintf("%g-year bin medians", AGE_BIN_WIDTH) else
      "Smoothed bin medians"
    txt(WIDTH_MM - 79.5, title_y, label, 7.5)
  }
  
  left <- 18
  base <- 15.5
  w <- WIDTH_MM - left - 23
  h <- title_y - base - 8
  scale_y <- switch(Y_SCALE, linear = identity, sqrt = sqrt,
                    stop("Y_SCALE must be linear or sqrt."))
  xx <- function(age) age * w / AGE_MAX
  yy <- function(agb) scale_y(agb) * h / scale_y(AGB_VIEW_MAX)
  
  hex <- make_hexagons(xx(p$visible$age), yy(p$visible$agb), w, HEX_COLUMNS)
  key <- density_key(hex$n)
  pushViewport(viewport(x = mm(left), y = mm(base), width = mm(w),
                        xscale = c(0, w), yscale = c(0, h),
                        height = mm(h), just = c("left", "bottom"), clip = "on"))
  grid.polygon(mm(hex$x), mm(hex$y), id.lengths = rep(6L, length(hex$n)),
               gp = gpar(fill = key$fill, col = key$fill, lwd = 0.19,
                         linejoin = "round"))
  if (!is.null(series)) median_line(xx(series$age), yy(series$agb))
  popViewport()
  
  xt <- seq(0, AGE_MAX, 50)
  yt <- if (Y_SCALE == "sqrt") c(0, 50, 150, 300, 450, AGB_VIEW_MAX) else
    seq(0, AGB_VIEW_MAX, by = 100)
  yt <- sort(unique(yt[yt <= AGB_VIEW_MAX]))
  draw_rule(left, base, left + w, base, INK, 0.78)
  draw_rule(left, base, left, base + h, INK, 0.78)
  draw_rule(left + xx(xt), base, left + xx(xt), base - 1.25, INK, 0.72)
  draw_rule(left, base + yy(yt), left - 1.25, base + yy(yt), INK, 0.72)
  xlabels <- ifelse(xt == AGE_MAX, paste0(xt, "+"), as.character(xt))
  txt(left + xx(xt), base - 4.1, xlabels, 7.4, align = "centre")
  txt(left - 2.4, base + yy(yt), yt, 7.4, align = "right")
  txt(left + w / 2, base - 10.1, "Forest age (years)", 8.3, align = "centre")
  txt(4.4, base + h / 2, AGB_LABEL, 8.3,
      align = "centre", angle = 90)
  
  # A separate, calibrated colour scale leaves the sparse tail visible.
  kx <- left + w + 6
  ky <- base + h * 0.14
  kh <- h * 0.61
  kw <- 3.1
  txt(kx - 0.5, ky + kh + 8.2, "Count per", 7.1, face = "bold")
  txt(kx - 0.5, ky + kh + 4.7, "hexagon", 7.1, face = "bold")
  if ("LinearGradient" %in% dev.capabilities()$patterns) {
    fill <- linearGradient(key$colours, x1 = 0, x2 = 0, y1 = 0, y2 = 1)
    draw_rect(kx, ky, kw, kh, fill)
  } else {
    grid.raster(as.raster(matrix(rev(key$colours), ncol = 1)), x = mm(kx),
                y = mm(ky), width = mm(kw), height = mm(kh),
                just = c("left", "bottom"), interpolate = FALSE)
  }
  ty <- ky + kh * log(key$ticks) / log(key$upper)
  draw_rule(kx + kw, ty, kx + kw + 0.8, ty, MUTED, 0.6)
  txt(kx + kw + 1.7, ty, fmt(key$ticks), 7.15)
}

draw_figure <- function(p) {
  grid.newpage()
  # Fit small interactive devices while keeping the export at print size.
  physical <- c(WIDTH_MM, HEIGHT_MM)
  scale <- min(dev.size("in") * 25.4 / physical)
  pushViewport(viewport(width = unit(WIDTH_MM * scale, "mm"),
                        height = unit(HEIGHT_MM * scale, "mm"),
                        xscale = c(0, WIDTH_MM), yscale = c(0, HEIGHT_MM),
                        gp = gpar(cex = scale, lex = scale)))
  draw_composition(p$a)
  draw_biomass(p)
  popViewport()
}

# 8. Export at print size ----------------------------------------------------
save_figure <- function(p, folder, ext) {
  file <- file.path(folder, paste0(STEM, ".", ext))
  w <- WIDTH_MM / 25.4
  h <- HEIGHT_MM / 25.4
  switch(ext,
         pdf = cairo_pdf(file, width = w, height = h, family = FONT, bg = "white"),
         png = png(file, width = w, height = h, units = "in", res = PNG_DPI,
                   type = "cairo", bg = "white"),
         tif = tiff(file, width = w, height = h, units = "in", res = TIFF_DPI,
                    type = "cairo", compression = "lzw", bg = "white"),
         stop("Unknown output format.")
  )
  tryCatch(draw_figure(p), finally = dev.off())
  stopifnot(file.exists(file), file.size(file) > 0)
  message("Saved ", file)
}

main <- function() {
  args <- if (interactive() || sys.nframe() > 1L) character() else commandArgs(TRUE)
  path <- if (length(args) >= 1L) args[1L] else INPUT_CSV
  if (!file.exists(path) && interactive()) path <- file.choose()
  folder <- if (length(args) >= 2L) args[2L] else OUTPUT_DIR
  if (is.null(folder)) folder <- file.path(dirname(path), "base_data_plot")
  if (!all(capabilities(c("cairo", "png", "tiff"))))
    stop("This script requires an R build with Cairo, PNG and TIFF support.")
  stopifnot(TREND %in% c("median", "source_spline"), Y_SCALE %in% c("sqrt", "linear"),
            AGE_BIN_WIDTH > 0, AGB_VIEW_MAX > 0, HEX_COLUMNS > 0,
            HEX_COLUMNS == floor(HEX_COLUMNS), all(diff(AGE_BREAKS) > 0),
            length(AGE_COLS) == length(AGE_LABELS),
            length(AGE_BREAKS) == length(AGE_LABELS) + 1L)
  p <- prepare_panels(read_records(path))
  if (!dir.exists(folder) && !dir.create(folder, recursive = TRUE))
    stop("Cannot create output directory: ", folder)
  for (ext in c("pdf", "png", "tif")) save_figure(p, folder, ext)
  if (interactive()) draw_figure(p)
  invisible(p)
}

figure_data <- main()
