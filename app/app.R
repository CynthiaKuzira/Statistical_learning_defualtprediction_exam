# Credit default risk app: scores a client from the profile and a six-month repayment history
# with the three fitted models (GLMM, SVM and recurrent network). Run locally with shiny::runApp("app").

library(shiny)
library(tidyverse)
library(tidymodels)
library(kernlab)

glmm_app <- readRDS("glmm_model.rds")
svm_app  <- readRDS("svm_model.rds")
rnn_app  <- readRDS("rnn_model.rds")
settings <- readRDS("settings.rds")
test_clients <- read_csv("test_clients.csv", show_col_types = FALSE)

months <- c("Apr", "May", "Jun", "Jul", "Aug", "Sep")
status_choices <- c("-2 No credit used" = -2, "-1 Paid in full" = -1, "0 Revolving credit" = 0,
                    "1 One month late" = 1, "2 Two months late" = 2, "3 Three months late" = 3,
                    "4 Four months late" = 4, "5 Five months late" = 5, "6 Six months late" = 6,
                    "7 Seven months late" = 7, "8 Eight or more months late" = 8)

# Month inputs: index 6 is April and index 1 is September, as in the raw data
month_rows <- list()
for (m in 1:6) {
  idx <- 7 - m
  month_rows[[m]] <- fluidRow(
    column(2, strong(months[m])),
    column(4, selectInput(paste0("PAY_", idx), NULL, status_choices, selected = 0)),
    column(3, numericInput(paste0("BILL_AMT", idx), NULL, value = 20000, step = 1000)),
    column(3, numericInput(paste0("PAY_AMT", idx), NULL, value = 2000, min = 0, step = 500)))
}

ui <- fluidPage(
  titlePanel("Credit card default risk from a six-month history"),
  tabsetPanel(id = "tab",
    tabPanel("Single client",
      sidebarLayout(
        sidebarPanel(width = 6,
          actionButton("random_client", "Load a random test client"),
          hr(),
          fluidRow(
            column(4, numericInput("LIMIT_BAL", "Credit limit (NT$)", value = 100000, min = 10000, step = 10000)),
            column(4, numericInput("AGE", "Age", value = 35, min = 18, max = 100)),
            column(4, selectInput("SEX", "Sex", c("Male" = 1, "Female" = 2)))),
          fluidRow(
            column(6, selectInput("EDUCATION", "Education", c("Graduate school" = 1, "University" = 2, "High school" = 3, "Other" = 4))),
            column(6, selectInput("MARRIAGE", "Marital status", c("Married" = 1, "Single" = 2, "Other" = 3)))),
          fluidRow(column(2, ""), column(4, strong("Repayment status")), column(3, strong("Bill (NT$)")), column(3, strong("Paid (NT$)"))),
          month_rows),
        mainPanel(width = 6,
          h4("Predicted probability of default in October"),
          tableOutput("single_table"),
          textOutput("truth_text"),
          plotOutput("history_plot", height = "300px")))),
    tabPanel("Batch (CSV)",
      p("Upload a CSV file in the raw format of the UCI data (columns LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,",
        "PAY_1 to PAY_6, BILL_AMT1 to BILL_AMT6, PAY_AMT1 to PAY_AMT6; PAY_1 is September)."),
      fileInput("file", "CSV file", accept = ".csv"),
      downloadButton("download", "Download predictions"),
      tableOutput("batch_table"))))

server <- function(input, output, session) {

  truth <- reactiveVal(NULL)

  # Fill the form with a held-out test client
  observeEvent(input$random_client, {
    client <- test_clients %>% slice_sample(n = 1)
    for (v in c("LIMIT_BAL", "AGE", paste0("BILL_AMT", 1:6), paste0("PAY_AMT", 1:6))) {
      updateNumericInput(session, v, value = client[[v]])
    }
    for (v in paste0("PAY_", 1:6)) updateSelectInput(session, v, selected = client[[v]])
    updateSelectInput(session, "SEX", selected = client$SEX)
    updateSelectInput(session, "EDUCATION", selected = if_else(client$EDUCATION %in% c(0, 4, 5, 6), 4, client$EDUCATION))
    updateSelectInput(session, "MARRIAGE", selected = if_else(client$MARRIAGE == 0, 3, client$MARRIAGE))
    truth(paste0("Test client ", client$ID, ". Actual outcome: default = ", client$default, "."))
  })

  # Clients to score: the uploaded file on the batch tab, otherwise the form
  clients <- reactive({
    if (input$tab == "Batch (CSV)") {
      req(input$file)
      read_csv(input$file$datapath, show_col_types = FALSE)
    } else {
      values <- list(ID = 1, LIMIT_BAL = input$LIMIT_BAL, AGE = input$AGE, SEX = as.numeric(input$SEX),
                     EDUCATION = as.numeric(input$EDUCATION), MARRIAGE = as.numeric(input$MARRIAGE))
      for (v in c(paste0("PAY_", 1:6), paste0("BILL_AMT", 1:6), paste0("PAY_AMT", 1:6))) values[[v]] <- as.numeric(input[[v]])
      as_tibble(values)
    }
  })

  scores <- reactive({
    raw <- clients()
    if (!"ID" %in% names(raw)) raw$ID <- seq_len(nrow(raw))
    new_credit <- raw %>%
      mutate(EDUCATION = if_else(EDUCATION %in% c(0, 4, 5, 6), 4, EDUCATION),
             MARRIAGE  = if_else(MARRIAGE == 0, 3, MARRIAGE),
             SEX       = factor(SEX, levels = c(1, 2), labels = c("Male", "Female")),
             EDUCATION = factor(EDUCATION, levels = 1:4, labels = c("Graduate school", "University", "High school", "Other")),
             MARRIAGE  = factor(MARRIAGE, levels = 1:3, labels = c("Married", "Single", "Other")))

    status_m <- as.matrix(new_credit[, c("PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_1")])
    bill_m   <- as.matrix(new_credit[, c("BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1")])
    paid_m   <- as.matrix(new_credit[, c("PAY_AMT6", "PAY_AMT5", "PAY_AMT4", "PAY_AMT3", "PAY_AMT2", "PAY_AMT1")])
    n <- nrow(new_credit)

    # Recurrent network (plain-R GRU forward pass)
    w <- rnn_app$weights
    x_new <- array(0, dim = c(n, 6, 4))
    x_new[, , 1] <- (status_m - rnn_app$seq_scale$status_m) / rnn_app$seq_scale$status_s
    x_new[, , 2] <- ((status_m >= 1) - rnn_app$seq_scale$late_m) / rnn_app$seq_scale$late_s
    x_new[, , 3] <- (bill_m / new_credit$LIMIT_BAL - rnn_app$seq_scale$util_m) / rnn_app$seq_scale$util_s
    x_new[, , 4] <- (log1p(paid_m) - rnn_app$seq_scale$log_paid_m) / rnn_app$seq_scale$log_paid_s
    s_new <- bake(rnn_app$static_rec, new_data = new_credit %>% mutate(default = factor("No", levels = c("Yes", "No"))),
                  all_predictors(), composition = "matrix")
    units <- 32
    layer_input <- x_new
    for (k in 1:rnn_app$layers) {
      W <- w[[paste0("recurrent_", k)]][[1]]
      U <- w[[paste0("recurrent_", k)]][[2]]
      bias <- w[[paste0("recurrent_", k)]][[3]]
      h <- matrix(0, n, units)
      h_all <- array(0, dim = c(n, 6, units))
      for (t in 1:6) {
        xw <- sweep(matrix(layer_input[, t, ], nrow = n) %*% W, 2, bias[1, ], "+")
        hu <- sweep(h %*% U, 2, bias[2, ], "+")
        z <- plogis(xw[, 1:units, drop = FALSE] + hu[, 1:units, drop = FALSE])
        r <- plogis(xw[, units + 1:units, drop = FALSE] + hu[, units + 1:units, drop = FALSE])
        h_tilde <- tanh(xw[, 2 * units + 1:units, drop = FALSE] + r * hu[, 2 * units + 1:units, drop = FALSE])
        h <- z * h + (1 - z) * h_tilde
        h_all[, t, ] <- h
      }
      layer_input <- h_all
    }
    s_hidden <- pmax(sweep(s_new %*% w$profile_dense[[1]], 2, w$profile_dense[[2]], "+"), 0)
    joint <- pmax(sweep(cbind(h, s_hidden) %*% w$joint_dense[[1]], 2, w$joint_dense[[2]], "+"), 0)
    rnn_prob <- as.vector(plogis(joint %*% w$output[[1]] + as.numeric(w$output[[2]])))

    # GLMM dynamic prediction
    util_m <- bill_m / new_credit$LIMIT_BAL
    ratio_m <- cbind(NA, ifelse(bill_m[, 1:5, drop = FALSE] > 0, pmin(paid_m[, 2:6, drop = FALSE] / bill_m[, 1:5, drop = FALSE], 2), 1))
    beta <- glmm_app$beta
    eta_m <- matrix(0, n, 5)
    for (t in 3:7) {
      prev <- t - 1
      is_oct <- as.numeric(t == 7)
      lag_rev <- as.numeric(status_m[, prev] == 0)
      lag_lat <- as.numeric(status_m[, prev] >= 1)
      lag_sev <- pmax(status_m[, prev], 0)
      lag_u <- (util_m[, prev] - glmm_app$scale$util_m) / glmm_app$scale$util_s
      lag_r <- (ratio_m[, prev] - glmm_app$scale$ratio_m) / glmm_app$scale$ratio_s
      eta_m[, t - 2] <- beta["(Intercept)"] +
        (if (t > 3) beta[paste0("occasion", c("Jul", "Aug", "Sep", "Oct")[t - 3])] else 0) +
        beta["lag_revolving"] * lag_rev + beta["lag_late"] * lag_lat + beta["lag_sev"] * lag_sev +
        beta["lag_util"] * lag_u + beta["lag_ratio"] * lag_r +
        is_oct * (beta["lag_revolving:oct"] * lag_rev + beta["lag_late:oct"] * lag_lat + beta["lag_sev:oct"] * lag_sev +
                  beta["lag_util:oct"] * lag_u + beta["lag_ratio:oct"] * lag_r) +
        beta["init_late"] * as.numeric(status_m[, 1] >= 1) +
        beta["log_limit"] * (log(new_credit$LIMIT_BAL) - glmm_app$scale$limit_m) / glmm_app$scale$limit_s +
        beta["AGE"] * (new_credit$AGE - glmm_app$scale$age_m) / glmm_app$scale$age_s +
        beta["SEXFemale"] * (new_credit$SEX == "Female") +
        beta["EDUCATIONUniversity"] * (new_credit$EDUCATION == "University") +
        beta["EDUCATIONHigh school"] * (new_credit$EDUCATION == "High school") +
        beta["EDUCATIONOther"] * (new_credit$EDUCATION == "Other") +
        beta["MARRIAGESingle"] * (new_credit$MARRIAGE == "Single") +
        beta["MARRIAGEOther"] * (new_credit$MARRIAGE == "Other")
    }
    y_m <- (status_m[, 3:6, drop = FALSE] >= 1) * 1
    b_new <- rep(0, n)
    for (iter in 1:25) {
      p <- plogis(eta_m[, 1:4, drop = FALSE] + b_new)
      info <- rowSums(p * (1 - p)) + 1 / glmm_app$sigma2_b
      b_new <- b_new + (rowSums(y_m - p) - b_new / glmm_app$sigma2_b) / info
    }
    glmm_prob <- plogis((eta_m[, 5] + b_new) / sqrt(1 + pi^2 / info / 8))

    # SVM on trajectory features (same definitions as in the analysis)
    new_traj <- new_credit %>%
      transmute(ID, default = factor("No", levels = c("Yes", "No")), LIMIT_BAL, AGE, SEX, EDUCATION, MARRIAGE,
        status_last = PAY_1,
        status_prev = PAY_2,
        status_max = pmax(PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6),
        status_mean = (PAY_1 + PAY_2 + PAY_3 + PAY_4 + PAY_5 + PAY_6) / 6,
        status_slope = (2.5 * PAY_1 + 1.5 * PAY_2 + 0.5 * PAY_3 - 0.5 * PAY_4 - 1.5 * PAY_5 - 2.5 * PAY_6) / 17.5,
        months_late = (PAY_1 >= 1) + (PAY_2 >= 1) + (PAY_3 >= 1) + (PAY_4 >= 1) + (PAY_5 >= 1) + (PAY_6 >= 1),
        months_since_late = case_when(PAY_1 >= 1 ~ 0, PAY_2 >= 1 ~ 1, PAY_3 >= 1 ~ 2, PAY_4 >= 1 ~ 3,
                                      PAY_5 >= 1 ~ 4, PAY_6 >= 1 ~ 5, TRUE ~ 6),
        months_nouse = (PAY_1 == -2) + (PAY_2 == -2) + (PAY_3 == -2) + (PAY_4 == -2) + (PAY_5 == -2) + (PAY_6 == -2),
        util_last = BILL_AMT1 / LIMIT_BAL,
        util_mean = (BILL_AMT1 + BILL_AMT2 + BILL_AMT3 + BILL_AMT4 + BILL_AMT5 + BILL_AMT6) / (6 * LIMIT_BAL),
        util_slope = (2.5 * BILL_AMT1 + 1.5 * BILL_AMT2 + 0.5 * BILL_AMT3 - 0.5 * BILL_AMT4 - 1.5 * BILL_AMT5 -
                        2.5 * BILL_AMT6) / (17.5 * LIMIT_BAL),
        ratio_last = if_else(BILL_AMT2 > 0, pmin(PAY_AMT1 / BILL_AMT2, 2), 1),
        ratio_mean = (if_else(BILL_AMT2 > 0, pmin(PAY_AMT1 / BILL_AMT2, 2), 1) + if_else(BILL_AMT3 > 0, pmin(PAY_AMT2 / BILL_AMT3, 2), 1) +
                      if_else(BILL_AMT4 > 0, pmin(PAY_AMT3 / BILL_AMT4, 2), 1) + if_else(BILL_AMT5 > 0, pmin(PAY_AMT4 / BILL_AMT5, 2), 1) +
                      if_else(BILL_AMT6 > 0, pmin(PAY_AMT5 / BILL_AMT6, 2), 1)) / 5,
        log_paid_last = log1p(PAY_AMT1),
        log_paid_mean = log1p((PAY_AMT1 + PAY_AMT2 + PAY_AMT3 + PAY_AMT4 + PAY_AMT5 + PAY_AMT6) / 6))
    svm_prob <- predict(svm_app, new_traj, type = "prob")$.pred_Yes

    tibble(ID = raw$ID, GLMM = glmm_prob, `SVM (RBF)` = svm_prob, `Recurrent network` = rnn_prob)
  })

  output$single_table <- renderTable({
    scores() %>%
      select(-ID) %>%
      pivot_longer(everything(), names_to = "Model", values_to = "Probability") %>%
      left_join(settings$thresholds, by = c("Model" = "model")) %>%
      mutate(Decision = if_else(Probability >= threshold, "High risk: review", "Low risk"),
             Model = if_else(Model == settings$final, paste(Model, "(final model)"), Model),
             Probability = sprintf("%.1f%%", 100 * Probability),
             Threshold = sprintf("%.2f", threshold)) %>%
      select(Model, Probability, Threshold, Decision)
  })

  output$truth_text <- renderText(truth())

  output$history_plot <- renderPlot({
    tibble(month = factor(months, levels = months),
           Status = as.numeric(c(input$PAY_6, input$PAY_5, input$PAY_4, input$PAY_3, input$PAY_2, input$PAY_1)),
           `Utilisation (bill / limit)` = c(input$BILL_AMT6, input$BILL_AMT5, input$BILL_AMT4, input$BILL_AMT3,
                                            input$BILL_AMT2, input$BILL_AMT1) / input$LIMIT_BAL) %>%
      pivot_longer(-month) %>%
      ggplot(aes(month, value, group = 1)) +
      geom_line() +
      geom_point() +
      facet_wrap(~ name, scales = "free_y") +
      labs(x = NULL, y = NULL, title = "Entered six-month history") +
      theme_minimal(base_size = 13)
  })

  output$batch_table <- renderTable(head(scores(), 20), digits = 3)

  output$download <- downloadHandler(
    filename = "default_predictions.csv",
    content = function(file) write_csv(scores(), file))
}

shinyApp(ui, server)
