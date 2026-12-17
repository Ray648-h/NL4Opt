"""Apply V2 var-type token changes to the WSL subtask2 training/eval code.

Run from within the subtask2 directory (relative paths). Each edit asserts its
`old` string appears exactly once before replacing.
"""
import sys

EDITS = []


def E(path, old, new):
    EDITS.append((path, old, new))


# 1) constants.py — add var-type tokens
E("constants.py",
  "START_OF_OPERATOR = '<OPERATOR>'\nEND_OF_OPERATOR = '</OPERATOR>'\n",
  "START_OF_OPERATOR = '<OPERATOR>'\nEND_OF_OPERATOR = '</OPERATOR>'\nSTART_OF_VAR_TYPE = '<VAR_TYPE>'\nEND_OF_VAR_TYPE = '</VAR_TYPE>'\n")
E("constants.py",
  'TYPE_XY_CONST = "[XY_CONSTRAINT]"\n',
  'TYPE_XY_CONST = "[XY_CONSTRAINT]"\nTYPE_INTEGER = \'[INTEGER]\'\nTYPE_BINARY = \'[BINARY]\'\nTYPE_CONTINUOUS = \'[CONTINUOUS]\'\n')
E("constants.py",
  "    TYPE_XY_CONST,\n    ONE_TOKEN\n]",
  "    TYPE_XY_CONST,\n    ONE_TOKEN,\n    START_OF_VAR_TYPE,\n    END_OF_VAR_TYPE,\n    TYPE_INTEGER,\n    TYPE_BINARY,\n    TYPE_CONTINUOUS,\n]")

# 2) utils.py — vardecl branch
E("utils.py",
  '    mentions = []\n    if t == "objective" or t == "objvar":',
  '    mentions = []\n    if t == "vardecl":\n        # V1 extension: variable-domain declaration (integer / binary / continuous).\n        mentions.append([START_OF_VAR, " " + template["var"].strip(" ") + " ", END_OF_VAR])\n        mentions.append([START_OF_VAR_TYPE, " " + template["var_type"].strip(" ") + " ", END_OF_VAR_TYPE])\n        return mentions\n    if t == "objective" or t == "objvar":')

# 3) data.py — var_declarations into decoder chunks
E("data.py",
  "        obj_declaration = [example['obj_declaration']] if example['obj_declaration'] else []\n        templates = obj_declaration + example['const_declarations']",
  "        obj_declaration = [example['obj_declaration']] if example['obj_declaration'] else []\n        # V1 extension: optional variable-domain declarations (integer / binary).\n        var_declarations = example.get('var_declarations', [])\n        templates = obj_declaration + example['const_declarations'] + var_declarations")

# 4) parsers.py — var_types support
E("parsers.py",
  "from dataclasses import dataclass\n",
  "from dataclasses import dataclass, field\n")
E("parsers.py",
  "    # order mapping mapping each entity to its index\n    entities: Dict[str, int]\n",
  "    # order mapping mapping each entity to its index\n    entities: Dict[str, int]\n    # variable domain: name -> \"integer\" | \"binary\" | \"continuous\" (empty = continuous)\n    var_types: Dict[str, str] = field(default_factory=dict)\n")
E("parsers.py",
  "    # for general text parsing\n    def parse_text(self, x: str) -> str:\n        return x.strip()\n",
  "    # for general text parsing\n    def parse_text(self, x: str) -> str:\n        return x.strip()\n\n    # normalize a variable-domain token like \"[INTEGER]\" -> \"integer\"\n    def parse_var_type(self, x: str) -> str:\n        return re.sub(r\"[\\[\\]]\", \"\", (x or \"\").strip()).lower()\n")
E("parsers.py",
  "            root = self.xmltree(data)\n            # use iter instead of find_all in case of weird nesting\n            declarations = root.iter('DECLARATION')\n            # assuming one objective\n            objective = None\n            constraints = []\n",
  "            root = self.xmltree(data)\n            # materialize: the variable-domain pass below re-scans the same nodes\n            declarations = list(root.iter('DECLARATION'))\n            # assuming one objective\n            objective = None\n            constraints = []\n            var_types = {}\n")
E("parsers.py",
  "            # then do the constraints\n            for declaration in declarations:\n                if declaration.find('CONST_DIR') is not None:\n                    try:\n                        constraints.append(self.parse_constraint(declaration, objective.entities))\n                    except ValueError as e:\n                        if self.print_errors:\n                            logging.warning(f'Could not parse constraint, skipping: {e}')\n            return ProblemFormulation(objective, constraints, entities=objective.entities)",
  "            # then do the constraints and any variable-domain declarations\n            for declaration in declarations:\n                if declaration.find('CONST_DIR') is not None:\n                    try:\n                        constraints.append(self.parse_constraint(declaration, objective.entities))\n                    except ValueError as e:\n                        if self.print_errors:\n                            logging.warning(f'Could not parse constraint, skipping: {e}')\n                elif declaration.find('VAR_TYPE') is not None:\n                    var_node = declaration.find('VAR')\n                    type_node = declaration.find('VAR_TYPE')\n                    if var_node is not None and type_node is not None:\n                        name = self.parse_entity(var_node.text, objective.entities)\n                        var_types[name] = self.parse_var_type(type_node.text)\n            return ProblemFormulation(objective, constraints, entities=objective.entities, var_types=var_types)")
E("parsers.py",
  "            return ProblemFormulation(objective, constraints, order_mapping)",
  "            return ProblemFormulation(objective, constraints, order_mapping,\n                                      var_types=data.get('var_types', {}))")

# 5) data_per_declaration_span.py — var triggers
E("data_per_declaration_span.py",
  "            obj_triggers = [START_OF_OBJ_DIR + \" \" + x['text'].strip(\" \") + \" \" + END_OF_OBJ_DIR for x in content['spans'] if x['label'] == 'OBJ_DIR' and 'text' in x]\n\n            triggers = [tokenizer.encode(x)[1:-1] for x in obj_triggers + const_triggers]",
  "            obj_triggers = [START_OF_OBJ_DIR + \" \" + x['text'].strip(\" \") + \" \" + END_OF_OBJ_DIR for x in content['spans'] if x['label'] == 'OBJ_DIR' and 'text' in x]\n            # V1 extension: one synthetic trigger per variable-domain declaration.\n            var_triggers = [START_OF_VAR + \" \" + x['var'].strip(\" \") + \" \" + END_OF_VAR for x in content.get('var_declarations', [])]\n\n            triggers = [tokenizer.encode(x)[1:-1] for x in obj_triggers + const_triggers + var_triggers]")

# 6) data_per_declaration_attack.py + data_per_declaration_attack_train.py — var triggers (inline-tag)
ATTACK_OLD = ("            obj_triggers = [document[:x['start']] + \" \" + START_OF_OBJ_DIR + \" \" + x['text'].strip(\" \") + \" \" + END_OF_OBJ_DIR + document[x['end']:] for x in content['spans'] if x['label'] == 'OBJ_DIR' and 'text' in x]\n"
              "            # triggers = [tokenizer.encode(x)[1:-1] for x in obj_triggers + const_triggers]\n"
              "            triggers = [tokenizer([x], max_length=self.max_length, truncation=True)['input_ids'][0] for x in obj_triggers + const_triggers]")
ATTACK_NEW = ("            obj_triggers = [document[:x['start']] + \" \" + START_OF_OBJ_DIR + \" \" + x['text'].strip(\" \") + \" \" + END_OF_OBJ_DIR + document[x['end']:] for x in content['spans'] if x['label'] == 'OBJ_DIR' and 'text' in x]\n"
              "            # V1 extension: variable-domain declaration triggers (inline-tagged document).\n"
              "            var_spans = {}\n"
              "            for x in spans:\n"
              "                if x['label'] == 'VAR' and 'text' in x:\n"
              "                    var_spans.setdefault(x['text'], x)\n"
              "            var_triggers = []\n"
              "            for vd in content.get('var_declarations', []):\n"
              "                s = var_spans.get(vd['var'])\n"
              "                if s is not None:\n"
              "                    var_triggers.append(document[:s['start']] + \" \" + START_OF_VAR + \" \" + s['text'].strip() + \" \" + END_OF_VAR + document[s['end']:])\n"
              "            # triggers = [tokenizer.encode(x)[1:-1] for x in obj_triggers + const_triggers]\n"
              "            triggers = [tokenizer([x], max_length=self.max_length, truncation=True)['input_ids'][0] for x in obj_triggers + const_triggers + var_triggers]")
E("data_per_declaration_attack.py", ATTACK_OLD, ATTACK_NEW)
E("data_per_declaration_attack_train.py", ATTACK_OLD, ATTACK_NEW)

# 7) train_span.py / train_attack.py — init-checkpoint arg
TRAIN_ARG_OLD = "parser = ArgumentParser()\nparser.add_argument('-c', '--config', default='configs/naive.json')\nargs = parser.parse_args()"
TRAIN_ARG_NEW = ("parser = ArgumentParser()\nparser.add_argument('-c', '--config', default='configs/naive.json')\n"
                 "parser.add_argument('--init-checkpoint', type=str, default=None,\n"
                 "                    help='path to a prior checkpoint to initialize from (resize-aware)')\n"
                 "args = parser.parse_args()")
E("train_span.py", TRAIN_ARG_OLD, TRAIN_ARG_NEW)
E("train_attack.py", TRAIN_ARG_OLD, TRAIN_ARG_NEW)

TRAIN_INIT_OLD = "model.load_bert(model_name, cache_dir=config.bert_cache_dir, tokenizer=tokenizer)\n\nif not model_name.startswith('roberta'):\n    model.bert.resize_token_embeddings(len(tokenizer))\n\nif use_gpu:"
TRAIN_INIT_NEW = ("model.load_bert(model_name, cache_dir=config.bert_cache_dir, tokenizer=tokenizer)\n\n"
                  "if not model_name.startswith('roberta'):\n"
                  "    if args.init_checkpoint:\n"
                  "        # Resize-aware init from a prior checkpoint: shrink to the checkpoint's vocab\n"
                  "        # so load_state_dict(strict=True) matches, then grow to the current tokenizer\n"
                  "        # vocab, preserving trained rows and random-initialising only the newly added\n"
                  "        # SPECIAL_TOKENS (e.g. <VAR_TYPE>/[INTEGER]/[BINARY]).\n"
                  "        ckpt = torch.load(args.init_checkpoint, map_location='cpu')\n"
                  "        old_vocab = ckpt['model']['bert.model.shared.weight'].shape[0]\n"
                  "        model.bert.resize_token_embeddings(old_vocab)\n"
                  "        model.load_state_dict(ckpt['model'], strict=True)\n"
                  "        model.bert.resize_token_embeddings(len(tokenizer))\n"
                  "    else:\n"
                  "        model.bert.resize_token_embeddings(len(tokenizer))\n\n"
                  "if use_gpu:")
E("train_span.py", TRAIN_INIT_OLD, TRAIN_INIT_NEW)
E("train_attack.py", TRAIN_INIT_OLD, TRAIN_INIT_NEW)

# 8) evaluate_decode_mix.py — collect var declarations in mix()
MIX_OLD = ("        for i in id_to_idx_c[did]:\n"
           "            if 'CONST_DIR' in pred_texts_c[i]:\n"
           "                pred_f.append(pred_texts_c[i])\n"
           "                gold_f.append(gold_texts_c[i])\n"
           "                doc_f.append(did)\n"
           "                om_f.append(oms_c[i])\n"
           "                docs_f.append(docs_c[i])")
MIX_NEW = ("        for i in id_to_idx_c[did]:\n"
           "            if 'CONST_DIR' in pred_texts_c[i]:\n"
           "                pred_f.append(pred_texts_c[i])\n"
           "                gold_f.append(gold_texts_c[i])\n"
           "                doc_f.append(did)\n"
           "                om_f.append(oms_c[i])\n"
           "                docs_f.append(docs_c[i])\n"
           "            elif 'VAR_TYPE' in pred_texts_c[i]:\n"
           "                # V2: variable-domain declarations generated by the attack model.\n"
           "                pred_f.append(pred_texts_c[i])\n"
           "                gold_f.append(gold_texts_c[i])\n"
           "                doc_f.append(did)\n"
           "                om_f.append(oms_c[i])\n"
           "                docs_f.append(docs_c[i])")
E("evaluate_decode_mix.py", MIX_OLD, MIX_NEW)

# var-type accuracy helper (insert before main())
VARACC_OLD = "def main():\n    ap = argparse.ArgumentParser()"
VARACC_NEW = ("def var_type_accuracy(pred_f, gold_f, doc_f, om_f):\n"
              "    \"\"\"V2: variable-domain accuracy (name -> integer|binary|continuous).\"\"\"\n"
              "    parser = parsers.ModelOutputXMLParser(print_errors=False)\n"
              "    cur_id, cur_pred, cur_gold, cur_om = None, '', '', None\n"
              "    pred_maps, gold_maps = [], []\n\n"
              "    def finish():\n"
              "        if cur_id is None:\n"
              "            return\n"
              "        try:\n"
              "            pred_maps.append(parser.parse(cur_pred, cur_om).var_types)\n"
              "            gold_maps.append(parser.parse(cur_gold, cur_om).var_types)\n"
              "        except Exception:\n"
              "            pred_maps.append({})\n"
              "            gold_maps.append({})\n\n"
              "    for pt, gt, did, om in zip(pred_f, gold_f, doc_f, om_f):\n"
              "        if did != cur_id:\n"
              "            finish()\n"
              "            cur_id, cur_pred, cur_gold, cur_om = did, pt, gt, om\n"
              "        else:\n"
              "            cur_pred += pt\n"
              "            cur_gold += gt\n"
              "    finish()\n\n"
              "    num = denom = 0\n"
              "    for pm, gm in zip(pred_maps, gold_maps):\n"
              "        for name in gm:\n"
              "            denom += 1\n"
              "            if pm.get(name) == gm[name]:\n"
              "                num += 1\n"
              "    return num / max(1, denom)\n\n\n"
              "def main():\n    ap = argparse.ArgumentParser()")
E("evaluate_decode_mix.py", VARACC_OLD, VARACC_NEW)

METRIC_OLD = "        acc = test_utils.collate_score_declarations(pred_f, gold_f, doc_f, om_f, print_errors=False)\n        pr = parse_rate(pred_f, doc_f, om_f)"
METRIC_NEW = "        acc = test_utils.collate_score_declarations(pred_f, gold_f, doc_f, om_f, print_errors=False)\n        pr = parse_rate(pred_f, doc_f, om_f)\n        vta = var_type_accuracy(pred_f, gold_f, doc_f, om_f)"
E("evaluate_decode_mix.py", METRIC_OLD, METRIC_NEW)

HEADER_OLD = "    print(f\"{'strategy':22} {'accuracy':>10} {'parse_rate':>11} {'grammar_validity':>17}\")"
HEADER_NEW = "    print(f\"{'strategy':22} {'accuracy':>10} {'parse_rate':>11} {'grammar_validity':>17} {'var_type_acc':>12}\")"
E("evaluate_decode_mix.py", HEADER_OLD, HEADER_NEW)

ROW_OLD = "        m = {'accuracy': acc, 'parse_rate': pr, 'grammar_validity': gv}\n        print(f\"{name:22} {acc:>10.4f} {pr:>11.4f} {gv:>17.4f}\")"
ROW_NEW = "        m = {'accuracy': acc, 'parse_rate': pr, 'grammar_validity': gv, 'var_type_accuracy': vta}\n        print(f\"{name:22} {acc:>10.4f} {pr:>11.4f} {gv:>17.4f} {vta:>12.4f}\")"
E("evaluate_decode_mix.py", ROW_OLD, ROW_NEW)

# 9) grammar_state.py — var-type declaration grammar
E("grammar_state.py",
  "    START_OF_OPERATOR, END_OF_OPERATOR,\n    TYPE_UPPER_BOUND, TYPE_LOWER_BOUND,",
  "    START_OF_OPERATOR, END_OF_OPERATOR,\n    START_OF_VAR_TYPE, END_OF_VAR_TYPE,\n    TYPE_UPPER_BOUND, TYPE_LOWER_BOUND,")
E("grammar_state.py",
  "    TYPE_RATIO_CONST, TYPE_XBY_CONST, TYPE_XY_CONST,\n    SPECIAL_TOKENS, ONE_TOKEN,",
  "    TYPE_RATIO_CONST, TYPE_XBY_CONST, TYPE_XY_CONST,\n    TYPE_INTEGER, TYPE_BINARY, TYPE_CONTINUOUS,\n    SPECIAL_TOKENS, ONE_TOKEN,")
E("grammar_state.py",
  "        self.t_operator_s = one(START_OF_OPERATOR)\n        self.t_operator_e = one(END_OF_OPERATOR)\n",
  "        self.t_operator_s = one(START_OF_OPERATOR)\n        self.t_operator_e = one(END_OF_OPERATOR)\n        self.t_vartype_s = one(START_OF_VAR_TYPE)\n        self.t_vartype_e = one(END_OF_VAR_TYPE)\n")
E("grammar_state.py",
  "            TYPE_XY_CONST: seq(f\" {TYPE_XY_CONST} \"),\n        }\n        self.seq_is = seq(\" [is] \")",
  "            TYPE_XY_CONST: seq(f\" {TYPE_XY_CONST} \"),\n        }\n        self.vartype_seqs = {\n            TYPE_INTEGER: seq(f\" {TYPE_INTEGER} \"),\n            TYPE_BINARY: seq(f\" {TYPE_BINARY} \"),\n            TYPE_CONTINUOUS: seq(f\" {TYPE_CONTINUOUS} \"),\n        }\n        self.seq_is = seq(\" [is] \")")
E("grammar_state.py",
  "            'obj_dir': ((self.t_objdir_e,), 'obj_name_open'),",
  "            'obj_dir': ((self.t_objdir_e,), 'obj_name_open'),\n            'vardecl_var': ((self.t_var_e,), 'vardecl_type_open'),")
E("grammar_state.py",
  "            'tail_xy_var2_open': (self.t_var_s, 'tail_xy_var2'),\n        }",
  "            'tail_xy_var2_open': (self.t_var_s, 'tail_xy_var2'),\n            'vardecl_type_open': (self.t_vartype_s, 'vardecl_type'),\n        }")
E("grammar_state.py",
  "            'const_type': (self.consttype_seqs, None),",
  "            'const_type': (self.consttype_seqs, None),\n            'vardecl_type': (self.vartype_seqs, None),")
E("grammar_state.py",
  "        if name == 'const_type_close':\n            return frozenset([self.t_consttype_e])",
  "        if name == 'const_type_close':\n            return frozenset([self.t_consttype_e])\n        if name == 'vardecl_type_close':\n            return frozenset([self.t_vartype_e])")
E("grammar_state.py",
  "        if name == 'decl_first':\n            return frozenset([self.t_objdir_s, self.t_constdir_s])",
  "        if name == 'decl_first':\n            return frozenset([self.t_objdir_s, self.t_constdir_s, self.t_var_s])")
E("grammar_state.py",
  "        if name == 'const_type_close':\n            assert tok == self.t_consttype_e\n            return self._tail_state(st.const_type)",
  "        if name == 'const_type_close':\n            assert tok == self.t_consttype_e\n            return self._tail_state(st.const_type)\n        if name == 'vardecl_type_close':\n            assert tok == self.t_vartype_e\n            return GState('decl_end')")
E("grammar_state.py",
  "            if completed:\n                if name == 'const_type':\n                    return GState('const_type_close', const_type=matched_lab)\n                return GState(post)",
  "            if completed:\n                if name == 'const_type':\n                    return GState('const_type_close', const_type=matched_lab)\n                if name == 'vardecl_type':\n                    return GState('vardecl_type_close')\n                return GState(post)")
E("grammar_state.py",
  "        if name == 'decl_first':\n            if tok == self.t_objdir_s:\n                return GState('obj_dir')\n            if tok == self.t_constdir_s:\n                return GState('const_dir')\n            raise ValueError(f\"illegal token {tok} in decl_first\")",
  "        if name == 'decl_first':\n            if tok == self.t_objdir_s:\n                return GState('obj_dir')\n            if tok == self.t_constdir_s:\n                return GState('const_dir')\n            if tok == self.t_var_s:\n                return GState('vardecl_var')\n            raise ValueError(f\"illegal token {tok} in decl_first\")")


def main():
    fails = 0
    for path, old, new in EDITS:
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        n = src.count(old)
        if n != 1:
            print(f"[FAIL] {path}: old_str found {n} times (expected 1)")
            fails += 1
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(src.replace(old, new))
        print(f"[OK]   {path}")
    print(f"\nDONE  FAILURES={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
