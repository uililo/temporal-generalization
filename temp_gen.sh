python temp_gen_without_short_words.py ../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig 100 cpc-big
python temp_gen_without_short_words.py features/cpc-aud-595 100 cpc-595
python temp_gen_without_short_words.py features/cpc-aud-500 100 cpc-500
python temp_gen_without_short_words.py ../orthogonal-subspaces/features/dev-clean/logmel 100 logmel
python temp_gen_without_short_words.py ../orthogonal-subspaces/features/dev-clean/w2v2/layer9 50 w2v2

# COMMAND="python decodable_window.py ../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig 100 cpc-big"
# echo "${COMMAND}"
# eval "${COMMAND}"
# echo "running decodable_window.py for CPC-big"
# python decodable_window.py ../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig 100 cpc-big
# echo "running decodable_window.py for CPC-aud-500"
# python decodable_window.py features/cpc-aud-500 100 cpc-aud-500
# echo "running decodable_window.py for CPC-aud-595"
# python decodable_window.py features/cpc-aud-595 100 cpc-aud-595
# echo "running decodable_window.py for logmel"
# python decodable_window.py ../orthogonal-subspaces/features/dev-clean/logmel 100 logmel
# echo "running decodable_window.py for w2v2"
# python decodable_window.py ../orthogonal-subspaces/features/dev-clean/w2v2/layer9 50 w2v2
# echo "running generalize_across_context.py for CPC-aud-595"
# python generalize_across_context.py features/cpc-aud-595 100 cpc-aud-595
# echo "running generalize_across_position.py for CPC-aud-595"
# python generalize_across_position.py features/cpc-aud-595 100 cpc-aud-595
# echo "running generalize_across_position.py for CPC big"
# python generalize_across_position.py ../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig 100 cpc-big
