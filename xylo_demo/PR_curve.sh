 #! /bin/sh

for ((thr=270; thr<=400; thr+= 10)); do
   python PR_curve.py $thr
   echo "done for threshold = $thr"
done 




