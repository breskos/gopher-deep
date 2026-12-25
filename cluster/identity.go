package cluster

import (
	"context"
	"crypto/ed25519"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"math/big"
	"net"
	"time"
)

// identity proves that a computer knows the secret. All computers derive the same key from
// it and accept only connections from someone who has this key. TLS does the rest.
type identity struct{ config *tls.Config }

const minSecret = 16

// rounds makes guessing a bad secret expensive. It is a variable only so that the tests,
// which build hundreds of identities under the race detector, can lower it.
var rounds = 200_000

func newIdentity(secret string) (*identity, error) {
	if len(secret) < minSecret {
		return nil, fmt.Errorf("cluster: the secret needs at least %d characters, for example from \"openssl rand -hex 16\"", minSecret)
	}
	// Neither step fails with these fixed parameters.
	var (
		key         ed25519.PrivateKey
		public      ed25519.PublicKey
		certificate []byte
	)
	seed, err := pbkdf2.Key(sha256.New, secret, []byte("gopher-deep cluster 1"), rounds, ed25519.SeedSize)
	if err == nil {
		key = ed25519.NewKeyFromSeed(seed)
		public = key.Public().(ed25519.PublicKey)
		template := &x509.Certificate{SerialNumber: big.NewInt(1), NotAfter: time.Now().AddDate(10, 0, 0)}
		certificate, err = x509.CreateCertificate(rand.Reader, template, template, public, key)
	}
	if err != nil {
		return nil, fmt.Errorf("cluster: %w", err)
	}
	return &identity{&tls.Config{
		MinVersion:             tls.VersionTLS13,
		Certificates:           []tls.Certificate{{Certificate: [][]byte{certificate}, PrivateKey: key}},
		ClientAuth:             tls.RequireAnyClientCert,
		SessionTicketsDisabled: true,
		// There is no authority and no host name to check. VerifyConnection demands the one
		// right key instead, and TLS makes the other side prove that it has it.
		InsecureSkipVerify: true, //nolint:gosec // see above
		VerifyConnection: func(s tls.ConnectionState) error {
			if len(s.PeerCertificates) > 0 {
				if k, ok := s.PeerCertificates[0].PublicKey.(ed25519.PublicKey); ok && k.Equal(public) {
					return nil
				}
			}
			return ErrSecret
		},
	}}, nil
}

func (id *identity) server(ctx context.Context, raw net.Conn) (net.Conn, error) {
	return id.greet(ctx, tls.Server(raw, id.config))
}

func (id *identity) client(ctx context.Context, raw net.Conn) (net.Conn, error) {
	return id.greet(ctx, tls.Client(raw, id.config))
}

func (id *identity) greet(ctx context.Context, conn *tls.Conn) (net.Conn, error) {
	ctx, cancel := context.WithTimeout(ctx, greetTime)
	defer cancel()
	if err := conn.HandshakeContext(ctx); err != nil {
		if errors.Is(err, ErrSecret) {
			return nil, ErrSecret
		}
		return nil, fmt.Errorf("no encrypted connection: %w", err)
	}
	return conn, nil
}
