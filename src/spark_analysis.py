
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.preprocessing import PROJECT_ROOT, DATA_DIR


ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def main():
    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    spark = (
        SparkSession.builder
        .appName("NetworkIntrusionAnalysis")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    try:
        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .option("mode", "FAILFAST")
            .csv(str(DATA_DIR / "Train_data.csv"))
        )

        print("\nDataset dimensions:")
        print("Records:", df.count())
        print("Columns:", len(df.columns))

        print("\nSpark schema:")
        df.printSchema()

        class_summary = (
            df.groupBy("class")
            .count()
            .orderBy(F.desc("count"))
        )

        print("\nClass distribution:")
        class_summary.show()

        protocol_summary = (
            df.groupBy("protocol_type")
            .agg(
                F.count("*").alias("total_connections"),
                F.sum(
                    F.when(F.col("class") == "anomaly", 1)
                    .otherwise(0)
                ).alias("anomaly_count"),
            )
            .withColumn(
                "anomaly_rate_pct",
                F.round(
                    100.0 * F.col("anomaly_count")
                    / F.col("total_connections"),
                    2,
                )
            )
            .orderBy(F.desc("total_connections"))
        )

        print("\nProtocol analysis:")
        protocol_summary.show()

        service_summary = (
            df.groupBy("service")
            .agg(
                F.count("*").alias("total_connections"),
                F.sum(
                    F.when(F.col("class") == "anomaly", 1)
                    .otherwise(0)
                ).alias("anomaly_count"),
            )
            .withColumn(
                "anomaly_rate_pct",
                F.round(
                    100.0 * F.col("anomaly_count")
                    / F.col("total_connections"),
                    2,
                )
            )
            .orderBy(F.desc("total_connections"))
        )

        print("\nTop 10 services:")
        service_summary.show(10)

        class_summary.toPandas().to_csv(
            ARTIFACTS_DIR / "spark_class_summary.csv",
            index=False
        )

        protocol_summary.toPandas().to_csv(
            ARTIFACTS_DIR / "spark_protocol_summary.csv",
            index=False
        )

        service_summary.toPandas().to_csv(
            ARTIFACTS_DIR / "spark_service_summary.csv",
            index=False
        )

        print("Spark analysis completed successfully.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
