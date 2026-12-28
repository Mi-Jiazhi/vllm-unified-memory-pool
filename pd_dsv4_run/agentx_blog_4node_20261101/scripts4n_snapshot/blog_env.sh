# Serving knobs of the blog layouts (PLAN_agentx_pro_blog_layouts_4node.md),
# sourced by the blog drivers before run_3m.sh; run_3m.sh applies
# UKV_OVERRIDE_ENV after common.env.
export UKV_TREE_NAME=headrb1_fix
export UKV_MAX_BATCHED_TOKENS=4096
export UKV_OVERRIDE_ENV="UKV_D_MAX_NUM_SEQS=256 UKV_D_CAPTURE=256"
