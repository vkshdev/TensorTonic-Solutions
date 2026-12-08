def wordpiece_tokenize(text: str, vocab: dict,
                       unk_token: str = "[UNK]", max_word_length: int = 100) -> list:
    """
    Returns the WordPiece tokens as a list of strings.
    """
    tokens = []
    for word in text.lower().split():
        if len(word) > max_word_length:
            tokens.append(unk_token)
            continue
        start = 0
        pieces = []
        while start < len(word):
            match = None
            for end in range(len(word), start, -1):
                piece = word[start:end]
                if start > 0:
                    piece = "##" + piece
                if piece in vocab:
                    match = piece
                    break
            if match is None:
                pieces = [unk_token]
                break
            pieces.append(match)
            if start == 0:
                start += len(match)
            else:
                start += len(match) - 2
        tokens.extend(pieces)
    return tokens