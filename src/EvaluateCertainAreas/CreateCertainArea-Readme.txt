Goal:
將圖片中某個面積以下的山崩刪除，並建立一張新的圖。

Libraries:

1. opencv-python
2. numpy

Instructions(Execution steps):

1. 首先讀取圖片GroundTruth以及預測的圖片，設定路徑。
2. 第12行設定總共有哪些面積以下的山崩需要被刪除，中括號內填數字逗號分隔。
3. 34、35行設定輸出路徑，檔案名稱會根據面積大小存圖片。
4. 執行後，設定的路徑會出現不同面積大小的圖片，接著再執行CalculateConfusionMatrix.py。



