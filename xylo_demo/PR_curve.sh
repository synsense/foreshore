 #! /bin/sh

for ((i=0; i<=1; i+= 1)); do
   python PR_curve.py $i
   echo "done for option = $i"
done 




