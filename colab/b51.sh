cd /content/cv
D=/content/drive/MyDrive/cv4391; mkdir -p $D
mkdir -p ~/.kaggle && echo $KAGGLE_API_TOKEN > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
python -c "import kagglehub; kagglehub.dataset_download('sarbagyashakya/basketball-51-dataset')" > /dev/null 2>&1
R="/kaggle/input/basketball-51-dataset/Basketball_51 dataset"
python b51.py --root "$R" --out /content/b51 --train-clips 120 --val-clips 40 --stride 6 --min-crops 3
python train.py --data /content/b51 --out $D/head.pt
while pgrep -f prep.py > /dev/null; do sleep 30; done
python eval.py --data data2 --out $D/evh --methods "" --head $D/head.pt
