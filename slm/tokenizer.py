# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from slm.gpt import Config

SPECIAL_TOKENS = [
    "<[BOS]>",
    "<[EOS]>",
    "<[EOT]>",
    "<[SYSTEM]>",
    "<[USER]>",
    "<[ASSISTANT]>"
]


def text_iterator(dataset):
    for index, sample in enumerate(dataset):
        if index > 400000:
            break

        text = sample.get("text", "")

        if text:
            yield text


class CreateToken:
    def __init__(self, output_path="tokenizer.json"):
        self.path = output_path

        self.tokenizer = Tokenizer(BPE())
        self.tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )

        self.tokenizer.decoder = ByteLevelDecoder()
        self.trainer = BpeTrainer(
            vocab_size=Config.vocab_size,
            min_frequency=2,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=SPECIAL_TOKENS
        )

    def train(self, dataset, files = None):
        print("The tokenizer is starting training")

        if files is not None:
            self.tokenizer.train(files = files, trainer=self.trainer)
        else:
            self.tokenizer.train_from_iterator(text_iterator(dataset), trainer=self.trainer)

        self.tokenizer.save(self.path)

        print("Done!")


class LoadTokenizerFromFile:
    def __init__(self, file):
        self.tokenizer = Tokenizer.from_file(file)

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def get_bos_id(self):
        return self.tokenizer.token_to_id(SPECIAL_TOKENS[0])

    def get_eos_id(self):
        return self.tokenizer.token_to_id(SPECIAL_TOKENS[1])

    def get_eot_id(self):
        return self.tokenizer.token_to_id(SPECIAL_TOKENS[2])

    def get_system_id(self):
        return self.tokenizer.token_to_id(SPECIAL_TOKENS[3])

    def get_user_id(self):
        return self.tokenizer.token_to_id(SPECIAL_TOKENS[4])

    def get_assistant_id(self):
        return self.tokenizer.token_to_id(SPECIAL_TOKENS[5])

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()
