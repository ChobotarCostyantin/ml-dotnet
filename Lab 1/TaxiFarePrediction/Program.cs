using Microsoft.ML;
using TaxiFarePrediction;

var trainDataPath = Path.Combine(Environment.CurrentDirectory, "Data", "taxi-fare-train.csv");
var testDataPath = Path.Combine(Environment.CurrentDirectory, "Data", "taxi-fare-test.csv");
Path.Combine(Environment.CurrentDirectory, "Data", "Model.zip");

var mlContext = new MLContext(seed: 0);

var model = Train(mlContext, trainDataPath);
Evaluate(mlContext, model);
TestSinglePrediction(mlContext, model);
return;

ITransformer Train(MLContext context, string dataPath)
{
    var dataView = context.Data.LoadFromTextFile<TaxiTrip>(dataPath, hasHeader: true, separatorChar: ',');

    var pipeline = context.Transforms.CopyColumns(outputColumnName: "Label", inputColumnName: "FareAmount")
        .Append(context.Transforms.Categorical.OneHotEncoding(outputColumnName: "VendorIdEncoded", inputColumnName: "VendorId"))
        .Append(context.Transforms.Categorical.OneHotEncoding(outputColumnName: "RateCodeEncoded", inputColumnName: "RateCode"))
        .Append(context.Transforms.Categorical.OneHotEncoding(outputColumnName: "PaymentTypeEncoded", inputColumnName: "PaymentType"))
        .Append(context.Transforms.Concatenate("Features", "VendorIdEncoded", "RateCodeEncoded", "PassengerCount", "TripDistance", "PaymentTypeEncoded"))
        .Append(context.Regression.Trainers.FastTree());

    var transformerChain = pipeline.Fit(dataView);
    return transformerChain;
}

void Evaluate(MLContext context, ITransformer transformer)
{
    var dataView = context.Data.LoadFromTextFile<TaxiTrip>(testDataPath, hasHeader: true, separatorChar: ',');
    var predictions = transformer.Transform(dataView);
    var metrics = context.Regression.Evaluate(predictions);

    Console.WriteLine();
    Console.WriteLine($"*************************************************");
    Console.WriteLine($"* Model quality metrics evaluation         ");
    Console.WriteLine($"*------------------------------------------------");
    Console.WriteLine($"* RSquared Score:      {metrics.RSquared:0.##}");
    Console.WriteLine($"* Root Mean Squared Error:      {metrics.RootMeanSquaredError:0.##}");
}

void TestSinglePrediction(MLContext context, ITransformer transformer)
{
    var predictionFunction = context.Model.CreatePredictionEngine<TaxiTrip, TaxiTripFarePrediction>(transformer);

    var taxiTripSample = new TaxiTrip()
    {
        VendorId = "VTS",
        RateCode = "1",
        PassengerCount = 1,
        TripTime = 1140,
        TripDistance = 3.75f,
        PaymentType = "CRD",
        FareAmount = 0 // To predict. Actual/Observed = 15.5
    };

    var prediction = predictionFunction.Predict(taxiTripSample);

    Console.WriteLine($"**********************************************************************");
    Console.WriteLine($"Predicted fare: {prediction.FareAmount:0.####}, actual fare: 15.5");
    Console.WriteLine($"**********************************************************************");
}