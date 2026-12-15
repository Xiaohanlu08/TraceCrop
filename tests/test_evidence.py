import unittest
from tracecrop.evidence import assemble_rows


class EvidenceIntegrity(unittest.TestCase):
    def setUp(self):
        self.questions=[{"sample_id":str(i),"image_path":"image.jpg","question":"q"+str(i)} for i in range(2)]
        self.rows=[{"sample_id":q["sample_id"],"question":q["question"],"status":"ok","image_sha256":"a"*64} for q in self.questions]

    def test_out_of_order_fragments_restore_frozen_order(self):
        rows,locations=assemble_rows(self.questions,[("later",[self.rows[1]]),("first",[self.rows[0]])])
        self.assertEqual([r["sample_id"] for r in rows],["0","1"])
        self.assertEqual(locations["1"],("later",0))

    def test_duplicate_across_processes_rejected(self):
        with self.assertRaises(ValueError):
            assemble_rows(self.questions,[("a",self.rows),("b",[self.rows[0]])])

    def test_missing_and_unexpected_rejected(self):
        for rows in [[self.rows[0]],[*self.rows,{**self.rows[0],"sample_id":"extra"}]]:
            with self.assertRaises(ValueError):
                assemble_rows(self.questions,[("a",rows)])

    def test_changed_image_or_question_rejected(self):
        with self.assertRaises(ValueError):
            assemble_rows(self.questions,[("a",self.rows)],{"0":"b"*64,"1":"a"*64})
        with self.assertRaises(ValueError):
            assemble_rows(self.questions,[("a",[{**self.rows[0],"question":"changed"},self.rows[1]])])

    def test_label_bearing_input_rejected(self):
        with self.assertRaises(ValueError):
            assemble_rows([{**self.questions[0],"labels":["answer"]}],[("a",[self.rows[0]])])


if __name__=="__main__":
    unittest.main()
