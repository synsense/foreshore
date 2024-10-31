for ((i=0; i<=3; i+= 1)); do
   python record_afe_data_rockpool.py $i
   echo "done for sample = $i"
done 