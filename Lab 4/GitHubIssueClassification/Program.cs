using GitHubIssueClassification;
using Microsoft.ML;

var rootDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "../../../"));
var trainDataPath = Path.Combine(rootDir, "Data", "issues_train.tsv");
var testDataPath = Path.Combine(rootDir, "Data", "issues_test.tsv");
var modelPath = Path.Combine(rootDir, "Models", "model.zip");

Directory.CreateDirectory(Path.Combine(rootDir, "Models"));

var mlContext = new MLContext(seed: 0);

ITransformer trainedModel;
PredictionEngine<GitHubIssue, IssuePrediction> predEngine;

var trainingDataView = mlContext.Data.LoadFromTextFile<GitHubIssue>(trainDataPath, hasHeader: true);

var pipeline = ProcessData();
BuildAndTrainModel(trainingDataView, pipeline);
Evaluate();
SaveModelAsFile(mlContext, trainingDataView.Schema, trainedModel);
PredictIssue();
return;


IEstimator<ITransformer> ProcessData()
{
    // Перетворюємо Area у числовий Label, а текст Title та Description у вектори Features
    var estimatorChain = mlContext.Transforms.Conversion.MapValueToKey(inputColumnName: "Area", outputColumnName: "Label")
        .Append(mlContext.Transforms.Text.FeaturizeText(inputColumnName: "Title", outputColumnName: "TitleFeaturized"))
        .Append(mlContext.Transforms.Text.FeaturizeText(inputColumnName: "Description", outputColumnName: "DescriptionFeaturized"))
        .Append(mlContext.Transforms.Concatenate("Features", "TitleFeaturized", "DescriptionFeaturized"))
        .AppendCacheCheckpoint(mlContext);

    return estimatorChain;
}

void BuildAndTrainModel(IDataView dataView, IEstimator<ITransformer> estimator)
{
    var trainModel = estimator.Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy())
        .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

    trainedModel = trainModel.Fit(dataView);
    predEngine = mlContext.Model.CreatePredictionEngine<GitHubIssue, IssuePrediction>(trainedModel);

    var issue = new GitHubIssue()
    {
        Title = "WebSockets communication is slow in my machine",
        Description = "The WebSockets communication used under the covers by SignalR looks like is going slow in my development machine.."
    };

    var prediction = predEngine.Predict(issue);
    Console.WriteLine($"=============== Single Prediction just-trained-model Result: {prediction.Area} ===============");
}

void Evaluate()
{
    var testDataView = mlContext.Data.LoadFromTextFile<GitHubIssue>(testDataPath, hasHeader: true);
    var testMetrics = mlContext.MulticlassClassification.Evaluate(trainedModel.Transform(testDataView));

    Console.WriteLine($"*************************************************************************************************************");
    Console.WriteLine($"* Metrics for Multi-class Classification model - Test Data     ");
    Console.WriteLine($"*------------------------------------------------------------------------------------------------------------");
    Console.WriteLine($"* MicroAccuracy:    {testMetrics.MicroAccuracy:0.###}");
    Console.WriteLine($"* MacroAccuracy:    {testMetrics.MacroAccuracy:0.###}");
    Console.WriteLine($"* LogLoss:          {testMetrics.LogLoss:#.###}");
    Console.WriteLine($"* LogLossReduction: {testMetrics.LogLossReduction:#.###}");
    Console.WriteLine($"*************************************************************************************************************");
}

void SaveModelAsFile(MLContext context, DataViewSchema trainingDataViewSchema, ITransformer model)
{
    context.Model.Save(model, trainingDataViewSchema, modelPath);
}

void PredictIssue()
{
    var loadedModel = mlContext.Model.Load(modelPath, out _);

    var singleIssue = new GitHubIssue()
    {
        Title = "Entity Framework crashes",
        Description = "When connecting to the database, EF is crashing"
    };

    predEngine = mlContext.Model.CreatePredictionEngine<GitHubIssue, IssuePrediction>(loadedModel);
    var prediction = predEngine.Predict(singleIssue);

    Console.WriteLine($"=============== Single Prediction Result (Loaded Model): {prediction.Area} ===============");
}
