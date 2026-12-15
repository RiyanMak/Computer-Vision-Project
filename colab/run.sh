cd /content/cv
D=/content/drive/MyDrive/cv4391; mkdir -p $D
python prep.py > $D/prep.log 2>&1
cp data2/clips.csv $D/
python eval.py --data data2 --out $D/ev > $D/ev.log 2>&1
