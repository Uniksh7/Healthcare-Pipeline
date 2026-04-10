class DataLoader:
    def __init__(self,spark):
        self.spark=spark
 
    def load_csv(self,path):
        print(f"Loading data from: {path}")
        df = self.spark.read.csv(path, header=True, inferSchema=True)
        return df