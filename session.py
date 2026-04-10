from pyspark.sql import SparkSession
class SparkSessionManager:
 
    def __init__(self, app_name="cs_ev"):
        self.app_name = app_name
        self._session = None
 
    def get_session(self):
        if self._session is None:
            self._session = SparkSession.builder \
                .appName(self.app_name) \
                .getOrCreate()
            self._session.sparkContext.setLogLevel("WARN")
            print(f"SparkSession created: {self.app_name}")
        return self._session
 
    def stop(self):
        if self._session:
            self._session.stop()
            print("SparkSession stopped.")


