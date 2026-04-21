using BikeDemandForecasting;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.TimeSeries;
using static System.Data.SqlClient.SqlClientFactory;

var rootDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "../../../"));
var dbFilePath = Path.Combine(rootDir, "Data", "DailyDemand.mdf");
var modelPath = Path.Combine(rootDir, "Model", "MLModel.zip");

var connectionString = $"Data Source=(LocalDB)\\MSSQLLocalDB;AttachDbFilename={dbFilePath};Integrated Security=True;Connect Timeout=30;";

var mlContext = new MLContext();

var loader = mlContext.Data.CreateDatabaseLoader<ModelInput>();
const string query = "SELECT RentalDate, CAST(Year as REAL) as Year, CAST(TotalRentals as REAL) as TotalRentals FROM Rentals";
var dbSource = new DatabaseSource(Instance, connectionString, query);
var dataView = loader.Load(dbSource);

var firstYearData = mlContext.Data.FilterRowsByColumn(dataView, "Year", upperBound: 1);
var secondYearData = mlContext.Data.FilterRowsByColumn(dataView, "Year", lowerBound: 1);

var forecastingPipeline = mlContext.Forecasting.ForecastBySsa(
    outputColumnName: "ForecastedRentals",
    inputColumnName: "TotalRentals",
    windowSize: 7,
    seriesLength: 30,
    trainSize: 365,
    horizon: 7,
    confidenceLevel: 0.95f,
    confidenceLowerBoundColumn: "LowerBoundRentals",
    confidenceUpperBoundColumn: "UpperBoundRentals");

var forecaster = forecastingPipeline.Fit(firstYearData);

Evaluate(secondYearData, forecaster, mlContext);

var forecastEngine = forecaster.CreateTimeSeriesEngine<ModelInput, ModelOutput>(mlContext);
forecastEngine.CheckPoint(mlContext, modelPath);

Forecast(secondYearData, 7, forecastEngine, mlContext);
return;

void Evaluate(IDataView testData, ITransformer model, MLContext context)
{
    var predictions = model.Transform(testData);

    var actual = context.Data.CreateEnumerable<ModelInput>(testData, true)
        .Select(observed => observed.TotalRentals);

    var forecast = context.Data.CreateEnumerable<ModelOutput>(predictions, true)
        .Select(prediction => prediction.ForecastedRentals[0]);

    // Обчислення похибки
    var metrics = actual.Zip(forecast, (actualValue, forecastValue) => actualValue - forecastValue);

    var mae = metrics.Average(Math.Abs); 
    var rmse = Math.Sqrt(metrics.Average(error => Math.Pow(error, 2))); 

    Console.WriteLine("Evaluation Metrics");
    Console.WriteLine("---------------------");
    Console.WriteLine($"Mean Absolute Error: {mae:F3}");
    Console.WriteLine($"Root Mean Squared Error: {rmse:F3}\n");
}

void Forecast(IDataView testData, int horizon, TimeSeriesPredictionEngine<ModelInput, ModelOutput> engine, MLContext context)
{
    var forecast = engine.Predict();

    var forecastOutput = context.Data.CreateEnumerable<ModelInput>(testData, reuseRowObject: false)
        .Take(horizon)
        .Select((rental, index) =>
        {
            var rentalDate = rental.RentalDate.ToShortDateString();
            var actualRentals = rental.TotalRentals;
            var lowerEstimate = Math.Max(0, forecast.LowerBoundRentals[index]);
            var estimate = forecast.ForecastedRentals[index];
            var upperEstimate = forecast.UpperBoundRentals[index];

            return $"Date: {rentalDate}\n" +
                   $"Actual Rentals: {actualRentals}\n" +
                   $"Lower Estimate: {lowerEstimate}\n" +
                   $"Forecast: {estimate}\n" +
                   $"Upper Estimate: {upperEstimate}\n";
        });

    Console.WriteLine("Rental Forecast");
    Console.WriteLine("-----------------");
    foreach (var prediction in forecastOutput)
    {
        Console.WriteLine(prediction);
    }
}
