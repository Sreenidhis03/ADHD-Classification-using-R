# ADHD Explainable ML: review dashboard
# Run this app from the project folder; it reads the final_xgb_* artifacts:
# shiny::runApp("app_review.R")

required <- c(
  "review_results/final_xgb_class_metrics.csv",
  "review_results/final_xgb_confusion_matrix.csv",
  "review_results/final_xgb_summary.csv",
  "shap_top10_summary.csv",
  "shap_class3_summary.png"
)
missing <- required[!file.exists(required)]
if (length(missing)) stop("Required dashboard file(s) were not found relative to the current working directory: ", getwd(), ". Open the ADHD_Explainable_ML_Final project folder before running this app. The final_xgb_* files are created by the main modeling workflow; 07_external_review_evaluation.R creates separate xgboost_* files and does not create these final artifacts. Missing: ", paste(missing, collapse = ", "))
if (!requireNamespace("shiny", quietly = TRUE)) stop("Install the R package 'shiny' to run this dashboard.")

metrics <- read.csv(required[1], check.names = FALSE)
confusion <- as.matrix(read.csv(required[2], row.names = 1, check.names = FALSE))
summary <- read.csv(required[3], check.names = FALSE)
shap <- read.csv(required[4], check.names = FALSE)

ui <- shiny::fluidPage(
  shiny::titlePanel("ADHD Classification and Risk Factor Analysis"),
  shiny::p("Research and educational summary of saved model results. Not a diagnostic tool."),
  shiny::tabsetPanel(
    shiny::tabPanel("Evaluation",
      shiny::h3("Saved multiclass XGBoost evaluation"),
      shiny::p("Held-out test results recalculated from the saved labels and predictions."),
      shiny::tableOutput("summary"),
      shiny::tableOutput("metrics"),
      shiny::h4("Confusion matrix: rows are actual classes; columns are predictions"),
      shiny::tableOutput("confusion"),
      shiny::p("Class 2 was not predicted in the saved evaluation. Its zero precision and recall are reported as zero for macro-F1; precision is undefined when a model makes no predictions for a class.")
    ),
    shiny::tabPanel("SHAP (separate binary model)",
      shiny::h3("Class 3 versus Classes 0, 1, and 2"),
      shiny::p("This is a separate binary XGBoost model. Its SHAP values do not explain the multiclass model predictions."),
      shiny::tableOutput("shap"),
      shiny::imageOutput("shap_image", height = "650px"),
      shiny::p("SHAP describes model behavior; it does not establish causality or clinical validity.")
    ),
    shiny::tabPanel("Limitations",
      shiny::h3("Interpretation and data limitations"),
      shiny::tags$ul(
        shiny::tags$li("The dataset was downloaded from Kaggle, but the questionnaire instrument, collection method, class-label definition, and diagnostic validation are not documented in the supplied files or dataset page."),
        shiny::tags$li("The questionnaire scores show clear separation by class, but those items and derived scores are excluded from model predictors to reduce target leakage."),
        shiny::tags$li("Among the selected predictors, Classes 2 and 3 have similar averages, limiting subtype discrimination. Reweighting alone cannot create missing predictor information."),
        shiny::tags$li("The SHAP analysis applies only to a separate binary Class 3 versus all-others model."),
        shiny::tags$li("This analysis is not clinically validated and must not be used to diagnose or screen individuals.")
      )
    )
  )
)

server <- function(input, output, session) {
  output$summary <- shiny::renderTable(summary, digits = 4)
  output$metrics <- shiny::renderTable(metrics, digits = 3)
  output$confusion <- shiny::renderTable(as.data.frame(confusion), rownames = TRUE)
  output$shap <- shiny::renderTable(head(shap, 10), digits = 4)
  output$shap_image <- shiny::renderImage({
    list(src = normalizePath("shap_class3_summary.png"), contentType = "image/png", alt = "SHAP summary for the separate Class 3 versus other classes binary model")
  }, deleteFile = FALSE)
}

shiny::shinyApp(ui, server)

