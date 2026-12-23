# Independent R replication of the Python design analysis (msbench design).
#
# Usage: Rscript crosscheck.R <out-absolute-path>   (working directory: design-r)
#
# Reads <out>/crosscheck/data/* and the thresholds of the WP2.3 decision in
# <out>/g1_thresholds.csv, and writes <out>/crosscheck/r/<table>.csv with the file
# and column names of msbench.design.crosscheck.TABLES. Each function names the
# Python function it mirrors. README.md lists what this script does not repeat.

suppressPackageStartupMessages({
  library(jsonlite)
  library(lme4)
  library(survival)
})
options(warn = 1)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript crosscheck.R <out-absolute-path>")
OUT <- args[1]
DATA <- file.path(OUT, "crosscheck", "data")
RDIR <- file.path(OUT, "crosscheck", "r")
dir.create(RDIR, recursive = TRUE, showWarnings = FALSE)

plan <- fromJSON(file.path(DATA, "planning.json"), simplifyVector = TRUE)
read_data <- function(name) read.csv(file.path(DATA, name), stringsAsFactors = FALSE)
write_table <- function(df, name) {
  write.csv(df, file.path(RDIR, paste0(name, ".csv")), row.names = FALSE)
  invisible(df)
}
quantities <- function(values) {
  data.frame(quantity = names(values), value = as.numeric(unlist(values)), row.names = NULL)
}
# numpy.isclose with default tolerances.
is_close <- function(a, b) abs(a - b) <= 1e-8 + 1e-5 * abs(b)
# Tight optimiser settings for every REML fit.
reml_control <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))

# ---------------------------------------------------------------- H3: analytic power

# h3.power_ni: one-sided paired non-inferiority t test; method "t" or "normal".
power_ni <- function(n, sd, margin, cost, alpha, method = "t") {
  ncp <- (margin - cost) / sd * sqrt(n)
  if (method == "normal") return(pnorm(ncp - qnorm(1 - alpha)))
  df <- n - 1
  pt(qt(1 - alpha, df), df, ncp = ncp, lower.tail = FALSE)
}
# h3.power_sup
power_sup <- function(n, dz, alpha, method = "t") power_ni(n, 1, dz, 0, alpha, method)

# h3.n_required: smallest integer n >= 3 with power >= target.
n_required <- function(power_fn, target, n_min = 3L, n_max = 100000L) {
  for (last in c(1000L, n_max)) {  # few cases need more than 1000
    n <- n_min:last
    ok <- which(power_fn(n) >= target)
    if (length(ok)) return(n[ok[1]])
  }
  stop("target power not reached below n_max")
}

# h3._grid_values: np.arange(lo, hi + step/2, step) plus the end points, rounded to 4 decimals.
grid_values <- function(lo, hi, step) {
  k <- ceiling((hi + step / 2 - lo) / step - 1e-12)
  sort(unique(round(c(lo + step * (0:(k - 1)), lo, hi), 4)))
}

# h3.analytic_grid
h3_grid <- function(plan) {
  p <- plan$wp43
  a <- p$alpha_one_sided
  g <- expand.grid(
    cost = sort(unique(round(c(grid_values(p$comfort_cost_range[1], p$comfort_cost_range[2], 0.05),
                               p$comfort_cost), 4))),
    margin = grid_values(p$margin_range[1], p$margin_range[2], 0.05),
    sd = sort(unique(round(c(grid_values(p$sd_paired_misc_range[1], p$sd_paired_misc_range[2], 0.05),
                             p$sd_paired_misc), 4)))
  )
  sup_t <- power_sup(p$n, p$dz_reading, a)
  g$n <- p$n
  g$implied_cue_benefit <- 2 * g$margin
  g$power_ni_t <- power_ni(p$n, g$sd, g$margin, g$cost, a)
  g$power_ni_normal <- power_ni(p$n, g$sd, g$margin, g$cost, a, "normal")
  g$power_sup_t <- sup_t
  g$power_joint_independent_t <- g$power_ni_t * sup_t
  g[, c("n", "sd", "margin", "cost", "implied_cue_benefit", "power_ni_t", "power_ni_normal",
        "power_sup_t", "power_joint_independent_t")]
}

# h3.n_required_table
h3_n_required <- function(plan) {
  p <- plan$wp43
  rows <- expand.grid(
    method = c("t", "normal"),
    sd = sort(unique(c(p$sd_paired_misc, p$sd_paired_misc_range))),
    margin = grid_values(p$margin_range[1], p$margin_range[2], 0.05),
    stringsAsFactors = FALSE
  )
  rows$n_required <- mapply(function(m, s, meth) {
    n_required(function(k) power_ni(k, s, m, p$comfort_cost, p$alpha_one_sided, meth), p$power_target)
  }, rows$margin, rows$sd, rows$method)
  rows$cost <- p$comfort_cost
  rows$target_power <- p$power_target
  rows$implied_cue_benefit <- 2 * rows$margin
  rows[, c("margin", "sd", "cost", "method", "target_power", "n_required", "implied_cue_benefit")]
}

# ---------------------------------------------------------------- H1: precision

h1_journeys <- function(plan) {
  wp13 <- plan$wp13$n * plan$wp13$journeys
  list(wp13 = wp13, held_out = plan$h1$heldout_journeys, pooled = wp13 + plan$h1$heldout_journeys)
}
# h1.half_width_normal
half_width_normal <- function(p, n, alpha = 0.05) qnorm(1 - alpha / 2) * sqrt(p * (1 - p) / n)
# Wilson interval as in statsmodels proportion_confint(method = "wilson").
wilson <- function(x, n, alpha = 0.05) {
  z <- qnorm(1 - alpha / 2)
  ph <- x / n
  centre <- (ph + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z * sqrt(ph * (1 - ph) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
  c(centre - half, centre + half)
}

# h1.precision_table
h1_precision <- function(plan) {
  h <- plan$h1
  j <- h1_journeys(plan)
  rows <- list()
  for (label in c("pooled", "held_out")) {
    nj <- j[[label]]
    onsets <- nj * h$p_onset
    for (p in h$hit_rates) {
      ci <- wilson(round(p * onsets), round(onsets))  # round(): half to even, as Python
      base <- data.frame(set = label, journeys = nj, onsets = onsets, hit_rate = p,
                         half_width_normal = half_width_normal(p, onsets),
                         wilson_lo = ci[1], wilson_hi = ci[2],
                         half_width_wilson = (ci[2] - ci[1]) / 2, icc = 0, effective_onsets = onsets)
      rows[[length(rows) + 1L]] <- base
      if (label != "pooled") next
      wp13_onsets <- j$wp13 * h$p_onset
      for (rho in h$icc) {
        deff <- 1 + (plan$wp13$journeys - 1) * rho
        eff <- wp13_onsets / deff + (onsets - wp13_onsets)
        rows[[length(rows) + 1L]] <- transform(
          base, icc = rho, effective_onsets = eff, half_width_normal = half_width_normal(p, eff),
          wilson_lo = NA_real_, wilson_hi = NA_real_, half_width_wilson = NA_real_)
      }
    }
  }
  do.call(rbind, rows)
}

# h1.false_alarm_table: exact (Garwood) Poisson limits of the rate per journey.
h1_false_alarms <- function(plan) {
  h <- plan$h1
  j <- h1_journeys(plan)
  rows <- list()
  for (label in c("pooled", "held_out")) {
    n <- j[[label]]
    for (rate in h$false_alarm_rates) {
      k <- round(rate * n)
      rows[[length(rows) + 1L]] <- data.frame(
        set = label, journeys = n, rate_per_journey = rate, count = k,
        rate_lo = if (k > 0) qchisq(0.025, 2 * k) / 2 / n else 0,
        rate_hi = qchisq(0.975, 2 * k + 2) / 2 / n,
        limit = h$max_false_alarms_per_30min * h$journey_min / 30)
    }
  }
  do.call(rbind, rows)
}

# ---------------------------------------------------------------- load

# load.totals, load.peak_table and load.site_peaks, as one table of quantities.
load_table <- function(plan) {
  ld <- plan$load
  journeys <- c(wp13 = plan$wp13$n * plan$wp13$journeys,
                wp23 = plan$wp23$n * (1 + 2 * plan$wp23$replicates_per_cue),
                wp43 = plan$wp43$n * length(plan$wp43$arms))
  participants <- plan$wp13$n + plan$wp23$n + plan$wp43$n
  sessions <- ceiling(sum(journeys) * (1 + ld$over_recruitment) - 1e-9)
  driving_days <- sessions / ld$sessions_per_day
  track_days <- ld$track_days_per_pilot * ld$pilots + ld$track_days_g2 + ld$track_days_reserve
  values <- list(
    journeys = sum(journeys), participants = participants, sessions = sessions,
    participants_over_recruited = participants * (1 + ld$over_recruitment),
    driver_days_road = driving_days, technician_days_road = driving_days,
    track_days = track_days, driver_days_total = driving_days + track_days,
    session_hours = sessions * ld$session_h)
  sc <- plan$schedule
  per_site <- sapply(names(journeys), function(study) {
    journeys[[study]] * (1 + ld$over_recruitment) / ld$sessions_per_day / length(sc$sites[[study]])
  })
  window_quarters <- sapply(names(journeys), function(study) {
    diff(as.numeric(sc$windows[[study]])) + 1
  })
  for (study in names(journeys)) {
    for (weeks in ld$weeks_per_quarter) {
      values[[sprintf("peak_%s_%dwk", study, as.integer(weeks))]] <-
        per_site[[study]] / (window_quarters[[study]] * weeks)
    }
  }
  # Site peaks: the rates of all studies that run at a site in one quarter add up.
  all_sites <- sort(unique(unlist(sc$sites)))
  for (site in all_sites) {
    for (weeks in ld$weeks_per_quarter) {
      rate <- sapply(seq_len(sc$quarters), function(q) {
        sum(sapply(names(journeys), function(study) {
          win <- as.numeric(sc$windows[[study]])
          if (site %in% sc$sites[[study]] && q >= win[1] && q <= win[2]) {
            per_site[[study]] / (window_quarters[[study]] * weeks)
          } else {
            0
          }
        }))
      })
      values[[sprintf("peak_site_%s_%dwk", site, as.integer(weeks))]] <- max(rate)
    }
  }
  quantities(values)
}

# ---------------------------------------------------------------- H3: shared replicates

# h3.paired_tests on the exported replicates (forecast_driven minus always_on).
h3_reps <- function(plan) {
  p <- plan$wp43
  d <- read_data("h3_reps.csv")
  d <- d[order(d$rep, d$participant), ]
  tr <- d[d$arm == "forecast_driven", ]
  ct <- d[d$arm == "always_on", ]
  stopifnot(identical(tr$rep, ct$rep), identical(tr$participant, ct$participant))
  d_misc <- tr$misc - ct$misc
  d_read <- tr$reading - ct$reading
  by_rep <- function(x, f) tapply(x, tr$rep, f)
  n <- as.vector(table(tr$rep))
  t_ni <- (by_rep(d_misc, mean) - p$margin) / (by_rep(d_misc, sd) / sqrt(n))
  t_sup <- by_rep(d_read, mean) / (by_rep(d_read, sd) / sqrt(n))
  crit <- qt(1 - p$alpha_one_sided, n - 1)
  ni <- t_ni < -crit
  sup <- t_sup > crit
  list(
    stats = data.frame(rep = as.integer(names(t_ni)), t_ni = as.vector(t_ni), t_sup = as.vector(t_sup)),
    power = quantities(list(power_ni = mean(ni), power_sup = mean(sup), power_joint = mean(ni & sup)))
  )
}

# ---------------------------------------------------------------- moments (g1.py)

CONTROL <- 0L; CUE_A <- 1L; CUE_B <- 2L

# g1._cell_means: mean and count per person and condition (matrices n x 3).
cell_means <- function(y, cond) {
  ok <- !is.na(y)
  sums <- counts <- matrix(0, nrow(y), 3)
  for (c in 0:2) {
    hit <- ok & !is.na(cond) & cond == c
    sums[, c + 1] <- rowSums(ifelse(hit, y, 0))
    counts[, c + 1] <- rowSums(hit)
  }
  list(means = ifelse(counts > 0, sums / counts, NaN), counts = counts)
}
# Residual around the person-by-condition mean, as a matrix like y.
cell_resid <- function(y, cond, means) {
  i <- rep(seq_len(nrow(y)), ncol(y))
  matrix(y - means[cbind(i, as.vector(cond) + 1L)], nrow(y))
}

# g1.remove_period: subtract the period means of the cell residuals (mean over the persons of a study).
remove_period <- function(y, cond, study) {
  resid <- cell_resid(y, cond, cell_means(y, cond)$means)
  period <- rowsum(resid, study, na.rm = TRUE) / rowsum(1 * !is.na(resid), study)
  y - period[study, , drop = FALSE]
}

# g1.moments: y and cond are person x journey matrices (NA = missing journey), and study is the number
# of the study of each person (1, 2, ...). The condition of a missing journey never enters, so any
# value is fine there.
moments <- function(y, cond, study = rep(1L, nrow(y))) {
  total <- function(x) as.vector(rowsum(x, study, na.rm = TRUE))
  y <- remove_period(y, cond, study)
  cm <- cell_means(y, cond)
  resid <- cell_resid(y, cond, cm$means)
  resid[is.na(cond) | cond == CONTROL] <- NA
  # The period effects removed before cost one degree of freedom each.
  df <- total(rowSums(pmax(cm$counts[, 2:3] - 1, 0))) - (ncol(y) - 1)
  var_day <- total(rowSums(resid^2, na.rm = TRUE)) / df
  both <- cm$counts[, CUE_A + 1] > 0 & cm$counts[, CUE_B + 1] > 0
  d <- ifelse(both, cm$means[, CUE_A + 1] - cm$means[, CUE_B + 1], NA_real_)
  inv <- ifelse(both, 1 / cm$counts[, CUE_A + 1] + 1 / cm$counts[, CUE_B + 1], NA_real_)
  n <- total(as.numeric(both))
  delta <- total(d) / n
  var_d <- (total(d^2) - n * delta^2) / (n - 1)
  list(var_pc = (var_d - var_day * total(inv) / n) / 2, delta = delta, var_day = var_day,
       df_day = df, d = d, inv = inv)
}

# g1.calibrate for the design "proposed". R simulates the studies with its own random numbers, so the
# two thresholds differ by their Monte Carlo errors. The effects of persons and cues cancel in the
# estimate and are left out.
g1_t_pass <- function(plan, reps = 20000) {
  set.seed(1)
  w <- plan$wp23
  study <- rep(seq_len(reps), each = w$n)
  persons <- length(study)
  person <- rep(seq_len(persons), each = 1 + 2 * w$replicates_per_cue)
  arms <- rep(c(CONTROL, rep(c(CUE_A, CUE_B), w$replicates_per_cue)), persons)
  q <- 1 - w$false_pass_max
  step <- sqrt(q * (1 - q) / reps)
  rows <- lapply(sort(unique(c(w$sd_day_log_rate, w$sd_day_alternative))), function(sd_day) {
    shuffled <- arms[order(person, runif(length(person)))]
    cond <- matrix(shuffled, nrow = persons, byrow = TRUE)
    y <- w$period_slope_log_rate * (col(cond) - 1) + rnorm(length(cond), 0, sd_day)
    y[runif(length(y)) < w$missing_rate] <- NA
    t_pass <- unname(quantile(moments(y, cond, study)$var_pc, q + c(-step, 0, step)))
    data.frame(sd_day = sd_day, t_pass = t_pass[2], t_pass_se = (t_pass[3] - t_pass[1]) / 2)
  })
  do.call(rbind, rows)
}

# g1.expected_benefit: G = E[max(d, 0)] - max(delta, 0), d ~ N(delta, 2 sd_pc^2).
expected_benefit <- function(delta, sd_pc) {
  m <- abs(delta)
  s <- sqrt(2) * sd_pc
  z <- ifelse(s > 0, m / ifelse(s > 0, s, 1), Inf)
  ifelse(s > 0, m * pnorm(z) + s * dnorm(z) - m, 0)
}

# g1.benefit_upper_bound for one replicate, with the shared base draws z (B x n) and u (B).
benefit_upper_bound <- function(mom, z, u, level = 0.95) {
  valid <- !is.na(mom$inv)
  vpc <- max(mom$var_pc, 0)
  sd_i <- sqrt(2 * vpc + mom$var_day * mom$inv[valid])
  d_star <- mom$delta + sweep(z[, seq_along(valid), drop = FALSE][, valid, drop = FALSE], 2, sd_i, `*`)
  vday_star <- mom$var_day * qchisq(u, mom$df_day) / mom$df_day
  var_d <- apply(d_star, 1, var)
  vpc_star <- pmax((var_d - vday_star * mean(mom$inv[valid])) / 2, 0)
  g_star <- expected_benefit(rowMeans(d_star), sqrt(vpc_star))
  unname(quantile(g_star, level, type = 7))  # numpy default: linear interpolation
}

# REML variance components of the model with a person intercept and a person-by-cue effect shared by
# both cues (statsmodels vc_formula {"pc": "0 + is_a + is_b"}). Rows of the control condition have
# is_cue = 0 and carry no person-by-cue effect.
reml_components <- function(frame, formula) {
  frame$pc_group <- interaction(frame$participant, frame$cond, drop = TRUE)
  fit <- lmer(formula, frame, REML = TRUE, control = reml_control)
  vc <- as.data.frame(VarCorr(fit))
  list(var_pc = vc$vcov[vc$grp == "pc_group"],
       var_person = vc$vcov[vc$grp == "participant"],
       var_day = sigma(fit)^2)
}

# g1.reml_check on the exported replicates.
g1_reps <- function(plan) {
  d <- read_data("g1_reps.csv")
  n <- max(as.integer(sub("^P", "", d$participant)))
  journeys <- 1 + 2 * plan$wp23$replicates_per_cue
  rows <- lapply(sort(unique(d$rep)), function(r) {
    g <- d[d$rep == r, ]
    i <- as.integer(sub("^P", "", g$participant))
    y <- matrix(NA_real_, n, journeys)
    cond <- matrix(NA_integer_, n, journeys)
    y[cbind(i, g$period)] <- g$y
    cond[cbind(i, g$period)] <- match(g$cond, c("control", "A", "B")) - 1L
    mom <- moments(y, cond)
    g$cond <- factor(g$cond)
    g$period <- factor(g$period)
    g$is_cue <- g$is_a + g$is_b
    rm <- reml_components(g, y ~ cond + period + (1 | participant) + (0 + is_cue | pc_group))
    data.frame(rep = r, var_pc_mom = mom$var_pc, var_pc_reml = rm$var_pc,
               var_person_reml = rm$var_person, var_day_reml = rm$var_day,
               var_day_mom = mom$var_day, delta_mom = mom$delta)
  })
  do.call(rbind, rows)
}

# ---------------------------------------------------------------- WP4.3

# wp43.journey_table from the tables of the study folder.
wp43_journeys <- function(plan) {
  keys <- c("participant", "session")
  raw <- function(name) {
    read.csv(file.path(DATA, paste0("wp43_", name, ".csv")), stringsAsFactors = FALSE,
             colClasses = c(participant = "character", session = "character"))
  }
  tab <- merge(raw("sessions"), unique(raw("exposure")[keys]), by = keys)
  if (is.null(tab$period)) {
    number <- as.numeric(regmatches(tab$session, regexpr("[0-9]+$", tab$session)))
    tab <- tab[order(tab$participant, as.POSIXct(tab$date), number), ]
    tab$period <- ave(seq_len(nrow(tab)), tab$participant, FUN = seq_along)
  }
  tab <- tab[order(tab$participant, tab$period), ]
  tab$sequence <- ave(tab$condition, tab$participant, FUN = function(x) paste(x, collapse = " > "))

  step <- plan$measures$rating_interval_s
  planned <- step * seq_len((60 * plan$wp43$journey_min) %/% step)
  ratings <- raw("ratings")
  ratings <- ratings[!is.na(ratings$value), ]
  flag <- tab$stopped
  for (i in seq_len(nrow(tab))) {
    r <- ratings[ratings$participant == tab$participant[i] & ratings$session == tab$session[i], ]
    r <- r[order(r$t), ]
    # A planned time takes its nearest rating within half an interval.
    value <- vapply(planned, function(at) {
      near <- which(r$t >= at - step / 2 & r$t < at + step / 2)
      if (length(near)) r$value[near[which.min(abs(r$t[near] - at))]] else NA_real_
    }, numeric(1))
    last <- r[nrow(r), ]
    tab$stopped[i] <- last$value >= plan$safety$stop_misc || (!is.null(flag) && flag[i] %in% 1)
    # After a stop because of symptoms, the last rating holds until the planned end.
    if (tab$stopped[i]) value[planned - step / 2 > last$t] <- last$value
    tab$misc[i] <- mean(value, na.rm = TRUE)
  }
  tab$stopped <- as.logical(tab$stopped)
  names(tab)[names(tab) == "condition"] <- "arm"
  merge(tab, raw("task_summary"), by = keys, all.x = TRUE)
}

# wp43.paired_tests: each test uses the participants with its outcome in both arms.
wp43_paired <- function(tab, plan) {
  p <- plan$wp43
  tr <- tab[tab$arm == "forecast_driven", ]
  ct <- tab[tab$arm == "always_on", ]
  m <- merge(tr, ct, by = "participant", suffixes = c(".t", ".c"))
  d_misc <- na.omit(m$misc.t - m$misc.c)
  d_crs <- na.omit(m$crs.t - m$crs.c)
  ni <- t.test(d_misc - p$margin, mu = 0, alternative = "less")
  sup <- t.test(d_crs, mu = 0, alternative = "greater")
  a <- p$alpha_one_sided
  list(n_pairs = length(d_misc), misc_diff_mean = mean(d_misc), misc_diff_sd = sd(d_misc),
       ni_t = unname(ni$statistic), ni_p = ni$p.value, ni_reject = ni$p.value < a,
       n_pairs_crs = length(d_crs),
       crs_diff_mean = mean(d_crs), crs_dz = mean(d_crs) / sd(d_crs),
       sup_t = unname(sup$statistic), sup_p = sup$p.value, sup_reject = sup$p.value < a,
       h3 = ni$p.value < a && sup$p.value < a)
}

# wp43.mixed_models: REML, random person intercept, Wald z with the model's own SE.
wp43_mixed <- function(tab, plan) {
  p <- plan$wp43
  tab$arm <- factor(tab$arm, levels = p$arms)
  tab$period <- factor(tab$period)
  tab$sequence <- factor(tab$sequence)
  out <- list()
  for (spec in list(list("misc", p$margin, "less"), list("crs", 0, "greater"))) {
    outcome <- spec[[1]]
    fit <- lmer(as.formula(paste(outcome, "~ arm + period + sequence + site + (1 | participant)")),
                tab, REML = TRUE, control = reml_control)
    est <- unname(fixef(fit)["armforecast_driven"])
    se <- unname(sqrt(diag(as.matrix(vcov(fit))))["armforecast_driven"])
    z <- (est - spec[[2]]) / se
    pval <- if (spec[[3]] == "less") pnorm(z) else pnorm(z, lower.tail = FALSE)
    vc <- as.data.frame(VarCorr(fit))
    out[[paste0("lmm_", outcome, "_est")]] <- est
    out[[paste0("lmm_", outcome, "_se")]] <- se
    out[[paste0("lmm_", outcome, "_p")]] <- pval
    out[[paste0("lmm_", outcome, "_reject")]] <- pval < p$alpha_one_sided
    out[[paste0("lmm_", outcome, "_var_person")]] <- vc$vcov[vc$grp == "participant"]
    out[[paste0("lmm_", outcome, "_var_resid")]] <- sigma(fit)^2
  }
  out
}

# wp43.usable_time: Cox model stratified by participant (Breslow ties) and Kaplan-Meier medians.
# The median is the first event time with S(t) below 0.5. S(t) is a rounded product, so a value of
# exactly 0.5 needs a tolerance.
wp43_usable <- function(tab) {
  tab$treated <- as.numeric(tab$arm == "forecast_driven")
  tab$reactive <- as.numeric(tab$arm == "reactive")
  fit <- coxph(Surv(usable_time_s, usable_event) ~ treated + reactive + strata(participant),
               data = tab, ties = "breslow")
  se <- sqrt(diag(vcov(fit)))
  b <- coef(fit)
  out <- list(cox_log_hr_treated = unname(b["treated"]), cox_se_treated = unname(se["treated"]),
              cox_p_treated = unname(2 * pnorm(-abs(b["treated"] / se["treated"]))),
              cox_log_hr_reactive = unname(b["reactive"]))
  for (arm in sort(unique(tab$arm), method = "radix")) {
    g <- tab[tab$arm == arm, ]
    sf <- survfit(Surv(usable_time_s, usable_event) ~ 1, data = g)
    below <- which(sf$surv < 0.5 - 1e-9)
    out[[paste0("km_median_s_", arm)]] <- if (length(below)) sf$time[below[1]] else NaN
  }
  out
}

wp43_all <- function(plan) {
  tab <- write_table(wp43_journeys(plan), "wp43_journeys")
  res <- c(list(n_participants = length(unique(tab$participant)), n_journeys = nrow(tab),
                n_stopped = sum(tab$stopped)),
           wp43_paired(tab, plan), wp43_mixed(tab, plan), wp43_usable(tab))
  quantities(lapply(res, as.numeric))
}

# ---------------------------------------------------------------- WP2.3

# wp23.analyse: moments, T_pass, bootstrap bound, decision, REML.
wp23_all <- function(plan, out) {
  w <- plan$wp23
  tab <- read_data("wp23_journeys.csv")
  people <- sort(unique(tab$participant), method = "radix")
  journeys <- 1 + 2 * w$replicates_per_cue
  y <- matrix(NA_real_, length(people), journeys)
  cond <- matrix(NA_integer_, length(people), journeys)
  idx <- cbind(match(tab$participant, people), tab$period)
  y[idx] <- tab$log_rate
  cond[idx] <- match(tab$condition, c("control", "vibrotactile", "visual")) - 1L
  mom <- moments(y, cond)

  th <- read.csv(file.path(out, "g1_thresholds.csv"), stringsAsFactors = FALSE)
  th <- th[th$design == "registered_fit" & is_close(th$sd_day, w$sd_day_log_rate), ]
  t_pass <- th$t_pass[1]
  cutoff <- th$benefit_cutoff[1]
  z <- as.matrix(read_data("wp23_bootstrap_z.csv"))
  u <- read_data("wp23_bootstrap_u.csv")$u
  ub <- benefit_upper_bound(mom, z, u)

  tab$cond <- factor(tab$condition)
  tab$period <- factor(tab$period)
  tab$is_cue <- as.numeric(tab$condition != "control")
  tab$site <- factor(tab$site)
  rm <- reml_components(tab, log_rate ~ cond + period + site + (1 | participant) + (0 + is_cue | pc_group))
  quantities(list(
    n_participants = length(people), n_journeys = nrow(tab),
    share_without_symptoms = mean(tab$max_rating == 0),
    mom_var_pc = mom$var_pc, mom_var_day = mom$var_day, mom_delta = mom$delta, t_pass = t_pass,
    g1_pass = mom$var_pc > t_pass,
    benefit_hat = expected_benefit(mom$delta, sqrt(max(mom$var_pc, 0))),
    benefit_upper_bound = ub, benefit_cutoff = cutoff, no_worthwhile_benefit = ub < cutoff,
    reml_var_pc = rm$var_pc, reml_var_person = rm$var_person, reml_var_day = rm$var_day))
}

# ---------------------------------------------------------------- WP1.3 / H1


# wp13.evaluate for one method and split. `sc` holds that method's scores, `onset` that split's onsets.
evaluate <- function(sc, onset, theta, plan) {
  warn_s <- plan$h1$warning_min * 60
  window_s <- plan$h1$alarm_window_min * 60
  merged <- merge(sc, onset[, c("participant", "session", "onset_t", "end_t")],
                  by = c("participant", "session"))
  merged <- merged[order(merged$participant, merged$session, merged$t), ]
  journeys <- split(merged, list(merged$participant, merged$session), drop = TRUE, sep = "\r")
  per <- lapply(journeys, function(g) {
    t_on <- g$onset_t[1]
    has_onset <- !is.na(t_on)
    stop_t <- if (has_onset) t_on else g$end_t[1]
    before <- g[g$t < stop_t, ]
    above <- before$score >= theta
    crossing <- above & !c(FALSE, head(above, -1))
    times <- before$t[crossing]
    in_time <- has_onset & times >= t_on - window_s & times <= t_on - warn_s
    list(onset = has_onset,
         warned = any(in_time),
         fa = sum(!in_time),
         minutes = stop_t / 60)
  })
  pull <- function(field, type) vapply(per, `[[`, type, field)
  hits <- sum(pull("warned", logical(1)))
  fa <- sum(pull("fa", numeric(1)))
  minutes <- sum(pull("minutes", numeric(1)))
  n_onsets <- sum(!is.na(onset$onset_t))
  list(hit_rate = if (n_onsets) hits / n_onsets else NaN,
       fa_per_30min = if (minutes > 0) fa / (minutes / 30) else NaN,
       onset = pull("onset", logical(1)), warned = pull("warned", logical(1)))
}

# wp13.choose_threshold: ascending candidates, `>=` keeps the highest threshold among equal hit rates.
choose_threshold <- function(sc, onset, plan) {
  best <- -1
  best_theta <- Inf
  # numpy rounds as rint(x * 100) / 100; R's round(x, 2) differs for some ties.
  for (theta in sort(unique(round(sc$score * 100) / 100))) {
    res <- evaluate(sc, onset, theta, plan)
    if (isTRUE(res$fa_per_30min <= plan$h1$max_false_alarms_per_30min) && isTRUE(res$hit_rate >= best)) {
      best <- res$hit_rate
      best_theta <- theta
    }
  }
  best_theta
}

# wp13.mcnemar_one_sided: exact one-sided test that `a` warns more often than `b`.
mcnemar_one_sided <- function(a, b) {
  only_a <- sum(a & !b)
  n <- only_a + sum(!a & b)
  if (n) binom.test(only_a, n, 0.5, alternative = "greater")$p.value else 1
}

# wp13.analyse
wp13_all <- function(plan) {
  scores <- read_data("wp13_scores.csv")
  on <- read_data("wp13_onsets.csv")
  methods <- c("conflict", "leaky_dose", "elapsed_time", "current_rating")
  out <- list(n_train = sum(on$split == "train"), n_test = sum(on$split == "test"))
  warned <- list()
  for (m in methods) {
    sel <- function(split) scores[scores$method == m & scores$split == split, ]
    theta <- choose_threshold(sel("train"), on[on$split == "train", ], plan)
    res <- evaluate(sel("test"), on[on$split == "test", ], theta, plan)
    out[[paste0(m, "_theta")]] <- theta
    out[[paste0(m, "_hit_rate")]] <- res$hit_rate
    out[[paste0(m, "_fa_per_30min")]] <- res$fa_per_30min
    warned[[m]] <- res$warned[res$onset]
  }
  out$test_onsets <- sum(!is.na(on$onset_t[on$split == "test"]))
  for (b in c("current_rating", "elapsed_time")) {
    out[[paste0("p_conflict_vs_", b)]] <- mcnemar_one_sided(warned$conflict, warned[[b]])
  }
  out$h1 <- all(out$p_conflict_vs_current_rating < plan$h1$alpha_one_sided,
                 out$p_conflict_vs_elapsed_time < plan$h1$alpha_one_sided) &&
    out$conflict_fa_per_30min <= plan$h1$max_false_alarms_per_30min
  test <- scores[scores$split == "test", ]
  for (m in c("conflict", "leaky_dose")) {
    g <- test[test$method == m, ]
    out[[paste0(m, "_mae_2min")]] <- mean(abs(g$score - g$obs_ahead))
  }
  out$q9_keep_conflict <- out$conflict_mae_2min < out$leaky_dose_mae_2min
  quantities(lapply(out, as.numeric))
}

# ---------------------------------------------------------------- run

write_table(h3_grid(plan), "h3_grid")
write_table(h3_n_required(plan), "h3_n_required")
write_table(h1_precision(plan), "h1_precision")
write_table(h1_false_alarms(plan), "h1_false_alarms")
write_table(load_table(plan), "load")
reps <- h3_reps(plan)
write_table(reps$stats, "h3_reps_stats")
write_table(reps$power, "h3_reps_power")
write_table(g1_reps(plan), "g1_reps")
write_table(g1_t_pass(plan), "g1_t_pass")
write_table(wp43_all(plan), "wp43")
write_table(wp23_all(plan, OUT), "wp23")
write_table(wp13_all(plan), "wp13")
cat("R replication written to", RDIR, "\n")
