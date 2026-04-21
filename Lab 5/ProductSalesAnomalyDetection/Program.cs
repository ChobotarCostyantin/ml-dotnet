using Microsoft.ML;
using ProductSalesAnomalyDetection;

var rootDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "../../../"));
var dataPath = Path.Combine(rootDir, "Data", "product-sales.csv");

const int docsize = 36;

var mlContext = new MLContext();

var dataView = mlContext.Data.LoadFromTextFile<ProductSalesData>(
    path: dataPath, 
    hasHeader: true, 
    separatorChar: ',');

DetectSpike(mlContext, docsize, dataView);
DetectChangepoint(mlContext, docsize, dataView);
return;

IDataView CreateEmptyDataView(MLContext context)
{
    IEnumerable<ProductSalesData> enumerableData = new List<ProductSalesData>();
    return context.Data.LoadFromEnumerable(enumerableData);
}

void DetectSpike(MLContext context, int docSize, IDataView productSales)
{
    Console.WriteLine("=================================================");
    Console.WriteLine("Detecting temporary changes in pattern (Spikes)");
    Console.WriteLine("=================================================");
    
    var iidSpikeEstimator = context.Transforms.DetectIidSpike(
        outputColumnName: nameof(ProductSalesPrediction.Prediction), 
        inputColumnName: nameof(ProductSalesData.numSales), 
        confidence: 95d, 
        pvalueHistoryLength: docSize / 4);

    ITransformer iidSpikeTransform = iidSpikeEstimator.Fit(CreateEmptyDataView(context));
    var transformedData = iidSpikeTransform.Transform(productSales);

    var predictions = context.Data.CreateEnumerable<ProductSalesPrediction>(transformedData, reuseRowObject: false);

    Console.WriteLine("Alert\tScore\tP-Value");

    foreach (var p in predictions)
    {
        if (p.Prediction is null) continue;
        var results = $"{p.Prediction[0]}\t{p.Prediction[1]:F2}\t{p.Prediction[2]:F2}";
        if (p.Prediction[0] == 1)
        {
            results += " <-- Spike detected";
        }
        Console.WriteLine(results);
    }
    Console.WriteLine("");
}

void DetectChangepoint(MLContext context, int docSize, IDataView productSales)
{
    Console.WriteLine("=======================================================");
    Console.WriteLine("Detecting Persistent changes in pattern (Change Points)");
    Console.WriteLine("=======================================================");
    
    var iidChangePointEstimator = context.Transforms.DetectIidChangePoint(
        outputColumnName: nameof(ProductSalesPrediction.Prediction), 
        inputColumnName: nameof(ProductSalesData.numSales), 
        confidence: 95d, 
        changeHistoryLength: docSize / 4);

    ITransformer iidChangePointTransform = iidChangePointEstimator.Fit(CreateEmptyDataView(context));
    var transformedData = iidChangePointTransform.Transform(productSales);

    var predictions = context.Data.CreateEnumerable<ProductSalesPrediction>(transformedData, reuseRowObject: false);

    Console.WriteLine("Alert\tScore\tP-Value\tMartingale value");

    foreach (var p in predictions)
    {
        if (p.Prediction is null) continue;
        var results = $"{p.Prediction[0]}\t{p.Prediction[1]:F2}\t{p.Prediction[2]:F2}\t{p.Prediction[3]:F2}";
        if (p.Prediction[0] == 1)
        {
            results += " <-- alert is on, predicted changepoint";
        }
        Console.WriteLine(results);
    }
    Console.WriteLine("");
}
