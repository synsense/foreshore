 #! /bin/sh

for ((thr=300; thr<=700; thr+= 10)); do
   python PR_curve.py $thr
   echo "done for threshold = $thr"
done 




