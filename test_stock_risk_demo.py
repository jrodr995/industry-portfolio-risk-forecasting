import unittest
import pandas as pd
from stock_risk_demo import COLS, panel, evaluate

class TestStockRisk(unittest.TestCase):
    def test_exact_calendar_join(self):
        raw=pd.DataFrame([[1,200001,.1,.1,1],[1,200003,.3,.1,1],[2,200001,.2,.2,1],[2,200002,.4,.2,1]],columns=COLS)
        result=panel(raw)
        self.assertTrue(pd.isna(result.loc[(result.permno==1)&(result.yyyymm==200001),"target"].iloc[0]))
        self.assertEqual(result.loc[(result.permno==2)&(result.yyyymm==200001),"target"].iloc[0],.4)
    def test_duplicate_keys(self):
        raw=pd.DataFrame([[1,200001,.1,.1,1]]*2,columns=COLS)
        with self.assertRaises(ValueError):
            panel(raw)
    def test_future_excluded(self):
        raw=pd.DataFrame([[1,202512,.1,.1,1],[1,202601,.3,.2,1]],columns=COLS)
        result=panel(raw)
        self.assertEqual(len(result),1)
        self.assertTrue(pd.isna(result.target.iloc[0]))
    def test_frozen_holdout(self):
        raw=pd.DataFrame([[1,201710,.1,.1,1],[1,201711,.2,.2,2],[1,201712,.3,.3,3],[1,201801,.4,.4,4],[1,201802,.5,.5,5]],columns=COLS)
        result=evaluate(raw)
        self.assertEqual(result["train_rows"],2)
        self.assertEqual(result["test_rows"],1)
        self.assertEqual(result["first_test_target"],"2018-02")

if __name__=="__main__":
    unittest.main()
