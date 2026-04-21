using Microsoft.ML.Data;

namespace ProductSalesAnomalyDetection;

public class ProductSalesData
{
    [LoadColumn(0)]
    public string? Month;

    [LoadColumn(1)]
    public float numSales;
}

public class ProductSalesPrediction
{
    // Змінив VectorType на 4, оскільки для ChangePoint алгоритм повертає масив із 4 значень
    // (Alert, Score, P-Value, Martingale)
    [VectorType(4)]
    public double[]? Prediction { get; set; }
}