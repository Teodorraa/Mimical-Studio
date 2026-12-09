import re
from datetime import timedelta
from unittest.mock import patch

from django.urls import reverse
from django.utils import timezone
from django.core import mail
from rest_framework import status
from rest_framework.test import APITestCase

from .models import OTPCode, RegistrationCode, User


class AuthApiTests(APITestCase):
    signup = {
        'email': 'newuser@example.com',
        'password': 'MimicalPass123!',
        'password2': 'MimicalPass123!',
    }

    def request_code(self):
        response = self.client.post(reverse('register'), self.signup)
        self.assertEqual(response.status_code, 202)
        self.assertNotIn('token', response.data)
        self.assertEqual(mail.outbox[-1].to, [self.signup['email']])
        return re.search(r'\b[0-9]{6}\b', mail.outbox[-1].body).group()

    def verify(self, code):
        return self.client.post(reverse('verify-registration'), {**self.signup, 'code': code})

    def test_registration_requires_email_code(self):
        code = self.request_code()
        self.assertFalse(User.objects.exists())
        self.assertEqual(self.client.post(reverse('login'), self.signup).status_code, 400)
        self.assertEqual(self.verify(code).status_code, 201)
        self.assertEqual(self.client.post(reverse('login'), self.signup).status_code, 200)
        self.assertEqual(self.verify(code).status_code, 400)

    def test_registration_resend_expiry_and_attempt_limit(self):
        with patch('users.views.secrets.randbelow', side_effect=[123, 456, 789]):
            self.assertEqual(self.request_code(), '000123')
            self.request_code()
            self.assertEqual(len(mail.outbox), 1)
            RegistrationCode.objects.update(sent_at=timezone.now() - timedelta(minutes=11))
            self.assertEqual(self.verify('000123').status_code, 400)
            self.assertEqual(self.request_code(), '000789')
        for _ in range(5):
            self.assertEqual(self.verify('000123').status_code, 400)
        self.assertEqual(self.verify('000789').status_code, 400)
        self.assertFalse(User.objects.exists())

    def test_registration_mail_failure_allows_immediate_retry(self):
        with patch('users.views.send_mail', side_effect=OSError):
            self.assertEqual(self.client.post(reverse('register'), self.signup).status_code, 503)
        self.request_code()

    def test_public_leaderboard_omits_email_and_masks_legacy_email_usernames(self):
        user = User.objects.create_user(username='old@example.com', email='new@example.com', xp=20)
        User.objects.create_user(username='mimi', email='mimi@example.com', xp=10)
        response = self.client.get(reverse('leaderboard'))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.data[0]), {'id', 'username', 'xp', 'streak'})
        self.assertEqual([row['username'] for row in response.data], [f'Learner {user.pk}', 'mimi'])
        self.assertNotIn(b'@', response.content)
        self.client.force_authenticate(user)
        self.assertEqual(self.client.get(reverse('profile')).data['email'], user.email)

    def test_login_returns_token(self):
        User.objects.create_user(
            username='existinguser',
            email='existing@example.com',
            password='MimicalPass123!',
        )

        response = self.client.post(
            reverse('login'),
            {
                'email': 'existing@example.com',
                'password': 'MimicalPass123!',
            },
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['token'])
        self.assertEqual(response.data['user']['email'], 'existing@example.com')

    def test_reset_code_changes_password_and_returns_token(self):
        user = User.objects.create_user(username='existinguser', email='existing@example.com')
        self.client.post(reverse('forgot-password'), {'email': user.email}, format='json')
        otp = OTPCode.objects.get(email=user.email, purpose=OTPCode.Purpose.PASSWORD_RESET)
        self.assertIn(otp.code, mail.outbox[0].body)
        response = self.client.post(
            reverse('reset-password'),
            {'email': user.email, 'code': otp.code, 'new_password': 'MimicalPass456!'},
            format='json',
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data['token'])
        user.refresh_from_db()
        self.assertTrue(user.check_password('MimicalPass456!'))
        otp.refresh_from_db()
        self.assertTrue(otp.is_used)
