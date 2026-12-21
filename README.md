# Statistical_learning_defualtprediction_exam
Credit Card Default Prediction (Statistical Learning Exam)

This project predicts whether a credit card client will default on their payment in October. It uses the Taiwan credit card data (UCI), which has six months of repayment history (April to September) for 30,000 clients. The data is treated as longitudinal, so each client's monthly history is modelled over time.

## Models
- **GLMM** (logistic mixed model with a random effect for each client)
- **SVM** (RBF kernel, trained on features that describe each client's six-month trend)
- **GRU** recurrent neural network (compared with an LSTM)

## Files
- `Data/` – the raw data and variable information
- `Defualt_prediction.Rmd` – full analysis code
- `Defualt_prediction_report.Rmd` – the written report
- `app/` – Shiny app that scores clients with the three fitted models
- `app_image.png` – screenshot of the app

## Running the app
Open R in the `app` folder and run:

```r
shiny::runApp()
```

You can score one client by entering their profile and six-month history, or upload a CSV to score many clients at once.

## Requirements
R with `shiny`, `tidyverse`, `tidymodels` and `kernlab`.
